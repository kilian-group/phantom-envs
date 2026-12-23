"""DR Tulu 2's live-web search and terminal service, with Parallel in place of Serper and Jina Reader.

The agent keeps DR Tulu 2's tools: `search` lists results as a title, a short snippet and a link, and
`webterminal` opens a page with `browse <url>` and runs a pipeline over it. Parallel's Search API finds the
results and its Extract API reads the pages. Results and pages are filtered as in our BrowseComp eval
(phantom_envs.retriever.web_parallel): blocked domains, pages that mention BrowseComp, and pages that quote
one of the benchmark's questions. The agent is told a filtered page is unavailable, as DR Tulu 2's own
service tells it of a blocked domain.

Usage, in DR Tulu 2's services env, with this repo's src/ on PYTHONPATH (eval_browsecomp.sh starts it):
    PARALLEL_API_KEY=... PARALLEL_BLOCKLIST=<file> PARALLEL_QUESTIONS=<tasks jsonl> PARALLEL_USAGE_LOG=<jsonl> \
        [PARALLEL_SEARCH_MODE=fast] [PARALLEL_REQUESTS_PER_MINUTE=500] DRTULU2_TERMINAL_REGISTRY=sqlite:///<file> \
        python -m uvicorn parallel_web_service:create_app --factory --app-dir third_party/dr_tulu2 --port 1214
"""

import json
import os
import re
import threading
import time
from typing import Any

import requests
from drtulu2.services.domains import BLOCKED_DOMAINS
from drtulu2.services.terminal_app import create_terminal_app
from fastapi import FastAPI
from literegistry.services.search_server import SearchRequest

from phantom_envs.retriever.web_parallel import (
    LEAK_PATTERN,
    MODE_PRICES,
    RETRY_STATUSES,
    QuestionQuoteFinder,
    Throttle,
    on_excluded_host,
)

SEARCH_URL: str = "https://api.parallel.ai/v1/search"
EXTRACT_URL: str = "https://api.parallel.ai/v1/extract"
# Dollars per page read
EXTRACT_PRICE: float = 0.001
# Serper-length snippets, as DR Tulu 2 shows: a result is a lead, and the agent reads the page to check it
SNIPPET_CHARS: int = 180
# Characters of excerpts a search asks for, as our eval does; the filters read all of them
EXCERPT_CHARS: int = 13000
UNAVAILABLE: str = "This source is unavailable."


def snippet(text: str) -> str:
    """Return the plain text of a result's excerpts, cut at a word to a Serper snippet's length."""
    text = re.sub(r"<[^>]*>", " ", text)  # HTML tags
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # Markdown links and images, to their text
    text = " ".join(re.sub(r"[#*_`>|]+", " ", text).split())
    if len(text) <= SNIPPET_CHARS:
        return text
    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + " ..."


class Parallel:
    """Sends requests to Parallel's APIs with retries and a shared rate, and logs each call's price."""

    def __init__(self, api_key: str, mode: str, usage_log: str, requests_per_minute: float) -> None:
        if mode not in MODE_PRICES:
            raise ValueError(f"Unknown search mode {mode!r} (expected one of {sorted(MODE_PRICES)})")
        self.mode = mode
        self.session = requests.Session()
        self.session.headers.update({"x-api-key": api_key, "Content-Type": "application/json"})
        self.throttle = Throttle(requests_per_minute)
        self.log_lock = threading.Lock()
        self.usage_log = open(usage_log, "a")  # noqa: SIM115 (open for the service's life)

    def post(self, url: str, body: dict[str, Any], attempts: int = 5) -> tuple[dict[str, Any], int]:
        """POST a request, again after a rate limit, a server error or a timeout.

        Returns:
            The response's JSON, and the number of attempts it took.
        """
        for attempt in range(1, attempts + 1):
            self.throttle.wait_for_turn()
            try:
                response = self.session.post(url, json=body, timeout=60)
                if response.status_code not in RETRY_STATUSES or attempt == attempts:
                    response.raise_for_status()
                    return response.json(), attempt
            except (requests.ConnectionError, requests.Timeout):
                if attempt == attempts:
                    raise
            time.sleep(min(2 ** (attempt - 1), 60))
        raise RuntimeError("unreachable")

    def log(self, entry: dict[str, Any]) -> None:
        """Append a call's line to the usage log."""
        with self.log_lock:
            self.usage_log.write(json.dumps({"time": time.time(), **entry}) + "\n")
            self.usage_log.flush()


def create_app() -> FastAPI:
    """Build the search and terminal service, configured from the environment (see the module docstring)."""
    parallel = Parallel(
        os.environ["PARALLEL_API_KEY"],
        os.getenv("PARALLEL_SEARCH_MODE", "fast"),
        os.environ["PARALLEL_USAGE_LOG"],
        float(os.getenv("PARALLEL_REQUESTS_PER_MINUTE", "500")),
    )
    # DR Tulu 2's blocked domains and ours: a blocklist file has a host per line, and # starts a comment
    with open(os.environ["PARALLEL_BLOCKLIST"]) as file:
        hosts = [line.split("#", 1)[0].strip() for line in file]
    domains = sorted(set(BLOCKED_DOMAINS) | {host for host in hosts if host})
    with open(os.environ["PARALLEL_QUESTIONS"]) as file:
        quotes = QuestionQuoteFinder([json.loads(line)["question"] for line in file if line.strip()])
    app = create_terminal_app()
    app.title = "DR Tulu 2 search and terminal on Parallel"

    def leak(url: str, title: str, text: str) -> str | None:
        """Why a page would leak the benchmark, if it would. The agent sees its URL too, which can spell out
        a question."""
        if on_excluded_host(url, domains):
            return "excluded host"
        page = "\n".join([url, title, text])
        match = LEAK_PATTERN.search(page)
        if match:
            return f"contains {match.group(0)!r}"
        question = quotes.quoted_question(page)
        return f"quotes question {question}" if question is not None else None

    def search(query: str, num_results: int) -> dict[str, Any]:
        """Search with Parallel, and answer as Serper does, without the pages that leak the benchmark."""
        body = {
            "objective": query,
            "search_queries": [query],
            "mode": parallel.mode,
            "max_chars_total": EXCERPT_CHARS,
            "advanced_settings": {"max_results": num_results, "source_policy": {"exclude_domains": domains}},
        }
        data, attempts = parallel.post(SEARCH_URL, body)
        results, dropped = [], []
        for result in data.get("results") or []:
            url, title = result.get("url") or "", result.get("title") or ""
            text = "\n".join(result.get("excerpts") or [])
            reason = leak(url, title, text)
            if reason:
                dropped.append({"url": url, "reason": reason})
            else:
                results.append({"title": title, "link": url, "url": url, "snippet": snippet(text)})
        parallel.log(
            {"mode": "search", "query": query, "pages": [r["url"] for r in results], "dropped": dropped,
             "price": MODE_PRICES[parallel.mode], "attempts": attempts}
        )  # fmt: skip
        return {"success": True, "mode": "query", "data": {"organic": results}}

    def read(url: str) -> dict[str, Any]:
        """Read a page with Parallel's Extract API, and answer as Jina Reader does, unless the page leaks."""
        if on_excluded_host(url, domains):
            parallel.log({"mode": "read", "url": url, "dropped": "excluded host", "price": 0.0})
            return {"success": False, "mode": "url", "error": UNAVAILABLE}
        data, attempts = parallel.post(
            EXTRACT_URL, {"urls": [url], "advanced_settings": {"full_content": True}}
        )
        page = (data.get("results") or [{}])[0]
        title, content = page.get("title") or "", page.get("full_content") or ""
        entry = {
            "mode": "read",
            "url": url,
            "chars": len(content),
            "price": EXTRACT_PRICE,
            "attempts": attempts,
        }
        if not content:
            error = (data.get("errors") or [{}])[0]
            parallel.log({**entry, "unreadable": error.get("error_type") or "no content"})
            return {
                "success": False,
                "mode": "url",
                "error": f"Could not read this page (HTTP {error.get('http_status_code')})",
            }
        reason = leak(url, title, content)
        if reason:
            parallel.log({**entry, "dropped": reason})
            return {"success": False, "mode": "url", "error": UNAVAILABLE}
        parallel.log(entry)
        # In Jina Reader's default format, as DR Tulu 2's terminal receives pages
        text = f"Title: {title}\n\nURL Source: {url}\n\nMarkdown Content:\n{content}"
        return {
            "success": True,
            "mode": "url",
            "data": {"url": url, "title": title, "raw": text, "content": text},
        }

    @app.post("/search")
    def handle(request: SearchRequest) -> dict[str, Any]:
        """Answer one of the agent's searches or page reads; a call that fails comes back as failed."""
        started = time.monotonic()
        try:
            response = (
                read(request.url) if request.mode == "url" else search(request.query, request.num_results)
            )
        except Exception as error:  # noqa: BLE001 (the agent gets a failed call, the log the reason)
            parallel.log(
                {"mode": request.mode, "query": request.query, "url": request.url, "error": repr(error)[:300]}
            )
            response = {"success": False, "mode": request.mode, "error": "Search request failed"}
        return {"cache_hit": False, "execution_time": time.monotonic() - started, **response}

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Say that the service is up, with its search mode and the hosts it blocks."""
        return {"service": app.title, "mode": parallel.mode, "blocked_domains": domains}

    return app
