"""Web search with Parallel's Search API, as a retriever.

The agent's search tool stays the one it was trained with (search_tool.py), so a policy trained on a corpus
can be evaluated on the live web, as BrowseComp needs (scripts/benchmarks/browsecomp/eval.sh). Each search
sends the agent's query to Parallel, which returns the pages that best answer it, ordered by relevance, with
excerpts of each page chosen for the query. A page becomes a document in the shape of a BrowseComp-Plus page:
a front matter with its title, URL and date, then its excerpts. The document's id is its URL.

A search asks for a number of characters of excerpts over all of its pages (max_chars_total), which
Parallel shares out among them; the search server cuts each document to its first tokens after. The price
depends on the search mode and the number of pages, not on the excerpts' length.

Pages of excluded hosts are filtered out, by Parallel and again here. So are two kinds of page that can only
leak a benchmark's questions and answers: pages that mention "BrowseComp", and pages that quote one of the
benchmark's questions: 13 of its words in a row (benchmark_questions). The usage log names each page filtered out, and
why.

The API key is read from PARALLEL_API_KEY. The usage log records each search: its query, the pages it
returned and what it cost, or its error.

Usage:
    retriever = WebParallelRetriever(mode="fast", exclude_domains=["huggingface.co"], usage_log="usage.jsonl")
    [hits] = retriever.search(["Quadracci Pavilion Milwaukee Art Museum architect"], topk=5)
    hits[0].document.id, hits[0].document.contents
"""

import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from phantom_envs._types import Document, DocumentResult
from phantom_envs.retriever.base import Retriever

logger = logging.getLogger(__name__)

SEARCH_URL: str = "https://api.parallel.ai/v1/search"
API_KEY_ENV: str = "PARALLEL_API_KEY"
# Dollars per search, by mode, for up to 10 pages (Parallel's pricing). Each page past the 10th adds
# EXTRA_PAGE_PRICE.
MODE_PRICES: dict[str, float] = {"turbo": 0.001, "fast": 0.001, "basic": 0.005, "advanced": 0.005}
INCLUDED_PAGES: int = 10
EXTRA_PAGE_PRICE: float = 0.001
# Remove search results that contain these phrases: on BrowseComp, a page with "BrowseComp" verbatim can
# only leak its questions and answers
LEAK_PHRASES: tuple[str, ...] = ("BrowseComp",)
LEAK_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:" + "|".join(map(re.escape, LEAK_PHRASES)) + r")\b", re.IGNORECASE
)
# A page quotes a question if it holds this many of the question's words in a row: GPT-3's 13-gram rule for
# train-test overlap, also the lm-evaluation-harness's
QUOTE_WORDS: int = 13
# Statuses of a request that may pass if sent again
RETRY_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


class SearchFailed(Exception):
    """A search that failed on every attempt, with the number of attempts it took."""

    def __init__(self, reason: str, attempts: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.attempts = attempts


class Throttle:
    """Spaces out requests to stay under a cap on requests per minute. Safe to use from many threads."""

    def __init__(self, requests_per_minute: float) -> None:
        self.seconds_between_requests = 60.0 / requests_per_minute
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait_for_turn(self) -> None:
        """Wait until this thread may send its next request."""
        with self.lock:
            now = time.monotonic()
            wait = self.next_time - now
            self.next_time = max(now, self.next_time) + self.seconds_between_requests
        if wait > 0:
            time.sleep(wait)


def word_runs(text: str, length: int = QUOTE_WORDS) -> list[str]:
    """Return the text's runs of `length` consecutive words, lowercased and without punctuation.

    Args:
        text: The text.
        length: Words per run.

    Returns:
        Each run as its words joined by spaces, in the text's order; none if the text is shorter than a run.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [" ".join(words[start : start + length]) for start in range(len(words) - length + 1)]


class QuestionQuoteFinder:
    """Finds texts that quote one of a benchmark's questions.

    A text quotes a question if it holds QUOTE_WORDS of the question's words in a row, ignoring case and
    punctuation. Thirteen words in a row seldom repeat by chance, so such a page likely reproduces the
    benchmark, whose questions and answers it can leak.
    """

    def __init__(self, questions: Sequence[str]) -> None:
        """Index the questions' word runs.

        Args:
            questions: The benchmark's questions. One shorter than QUOTE_WORDS words is never quoted.
        """
        # Each run of words in any question, and the first question it comes from
        self.question_with_run: dict[str, int] = {}
        for question, text in enumerate(questions):
            for run in word_runs(text):
                self.question_with_run.setdefault(run, question)

    def quoted_question(self, text: str) -> int | None:
        """Return the index of the first question the text quotes, in the text's order, or None."""
        return next(
            (self.question_with_run[run] for run in word_runs(text) if run in self.question_with_run), None
        )


def search_price(mode: str, pages: int) -> float:
    """Return what one search costs, in dollars.

    Args:
        mode: Parallel's search mode.
        pages: The most pages the search asks for.
    """
    return MODE_PRICES[mode] + EXTRA_PAGE_PRICE * max(0, pages - INCLUDED_PAGES)


def page_contents(result: dict[str, Any]) -> str:
    """Render one of Parallel's results as a document: a front matter, then its excerpts.

    Args:
        result: The result, with url, title, publish_date and excerpts.

    Returns:
        The document's text.
    """
    front = ["---", f"title: {result.get('title') or ''}", f"url: {result['url']}"]
    if result.get("publish_date"):
        front.append(f"date: {result['publish_date']}")
    front.append("---")
    return "\n".join(front) + "\n" + "\n\n".join(excerpt.strip() for excerpt in result.get("excerpts") or [])


def on_excluded_host(url: str, exclude_domains: Sequence[str]) -> bool:
    """Whether a URL is on an excluded host or one of its subdomains."""
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return any(host == domain or host.endswith("." + domain) for domain in exclude_domains)


def describe(error: requests.RequestException) -> str:
    """Describe a failed request in one line, with the response's status and text if there was one."""
    if error.response is not None:
        return f"HTTP {error.response.status_code}: {error.response.text[:300]}"
    return f"{type(error).__name__}: {error}"


class WebParallelRetriever(Retriever):
    """Searches the web with Parallel's Search API. Safe to call from many threads."""

    def __init__(
        self,
        mode: str = "fast",
        exclude_domains: Sequence[str] = (),
        benchmark_questions: Sequence[str] = (),
        result_chars: int = 13000,
        usage_log: str | Path | None = None,
        requests_per_minute: float = 500.0,
        threads: int = 32,
        max_attempts: int = 5,
        backoff: float = 1.0,
        timeout: float = 60.0,
        session: requests.Session | None = None,
    ) -> None:
        """Set up the HTTP session and the log.

        Args:
            mode: Parallel's search mode: turbo, fast, basic or advanced.
            exclude_domains: Hosts whose pages no search returns, subdomains included: e.g. the hosts that
                publish a benchmark's questions and answers.
            benchmark_questions: Questions that no page a search returns may quote (QuestionQuoteFinder): a
                benchmark's, so that a page reproducing it cannot leak its answers.
            result_chars: Characters of excerpts a search asks for, over all of its pages.
            usage_log: If set, a JSONL file that gets one line per search: its query, the pages it returned,
                its price, the latency and the attempts, or its error.
            requests_per_minute: Most searches sent per minute, under the account's rate limit.
            threads: Most searches run at once.
            max_attempts: Most times a search is sent.
            backoff: Seconds before a search is sent the second time; the wait doubles with each further
                attempt, up to a minute.
            timeout: Seconds a request may take.
            session: Replaces the network, for tests.

        Raises:
            ValueError: If the mode is not one of Parallel's.
            RuntimeError: If PARALLEL_API_KEY is not set.
        """
        if mode not in MODE_PRICES:
            raise ValueError(f"Unknown search mode {mode!r} (expected one of {sorted(MODE_PRICES)})")
        self.api_key = os.environ.get(API_KEY_ENV)
        if not self.api_key:
            raise RuntimeError(f"Set {API_KEY_ENV} to search the web")
        self.mode = mode
        self.exclude_domains = [domain.lower().rstrip(".") for domain in exclude_domains]
        self.question_quotes = QuestionQuoteFinder(benchmark_questions)
        self.result_chars = result_chars
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.timeout = timeout
        self.session = session or requests.Session()
        self.throttle = Throttle(requests_per_minute)
        self.searchers = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="web-parallel")
        self.log_lock = threading.Lock()
        self.usage_log = open(usage_log, "a") if usage_log else None  # noqa: SIM115 (open for the retriever's life)

    def search(self, queries: list[str], topk: int) -> list[list[DocumentResult]]:
        """Search the web for each query, at once.

        Args:
            queries: The queries.
            topk: Pages per query.

        Returns:
            Per query, its pages, best first; none for a query that failed or was blank.
        """
        return list(self.searchers.map(lambda query: self.search_one(query, topk), queries))

    def search_one(self, query: str, topk: int) -> list[DocumentResult]:
        """Search the web for one query, and log what the search used."""
        query = query.strip()
        if not query:
            # Parallel needs a query; a blank one finds nothing and costs nothing
            self.log({"query": query, "pages": [], "price": 0.0, "attempts": 0})
            return []
        body: dict[str, Any] = {
            "objective": query,
            "search_queries": [query],
            "mode": self.mode,
            "max_chars_total": self.result_chars,
            "advanced_settings": {"max_results": topk},
        }
        if self.exclude_domains:
            body["advanced_settings"]["source_policy"] = {"exclude_domains": self.exclude_domains}
        started = time.monotonic()
        try:
            response, attempts = self.send(
                lambda: self.session.post(
                    SEARCH_URL, json=body, headers={"x-api-key": self.api_key}, timeout=self.timeout
                )
            )
        except SearchFailed as error:
            logger.error(f"A web search failed after {error.attempts} attempts: {error.reason}")
            self.log({"query": query, "error": error.reason, "attempts": error.attempts})
            return []
        results, dropped = [], []
        for result in [result for result in response.get("results") or [] if result.get("url")][:topk]:
            reason = self.drop_reason(result)
            if reason:
                dropped.append({"url": result["url"], "reason": reason})
            else:
                results.append(result)
        self.log(
            {
                "query": query,
                "search_id": response.get("search_id"),
                "pages": [result["url"] for result in results],
                "dropped": dropped,
                "excerpt_chars": sum(
                    len(excerpt) for result in results for excerpt in result.get("excerpts") or []
                ),
                "warnings": response.get("warnings"),
                "price": search_price(self.mode, topk),
                "latency_s": time.monotonic() - started,
                "attempts": attempts,
            }
        )
        # Parallel orders the pages best first, and gives no scores
        return [
            DocumentResult(document=Document(id=result["url"], contents=page_contents(result)))
            for result in results
        ]

    def drop_reason(self, result: dict[str, Any]) -> str | None:
        """Why a result is filtered out, or None to keep it."""
        if on_excluded_host(result["url"], self.exclude_domains):
            return "excluded host"
        # The page as Parallel returned it, before the search server cuts it to a snippet: its URL and title,
        # which the agent sees too (a URL can spell out a question), and its excerpts
        text = "\n".join([result["url"], result.get("title") or "", *(result.get("excerpts") or [])])
        match = LEAK_PATTERN.search(text)
        if match:
            return f"contains {match.group(0)!r}"
        question = self.question_quotes.quoted_question(text)
        return f"quotes question {question}" if question is not None else None

    def send(self, request: Callable[[], requests.Response]) -> tuple[dict[str, Any], int]:
        """Send a request, again while it fails in a way that may pass.

        Returns:
            The response's JSON, and the number of attempts it took.

        Raises:
            SearchFailed: If no attempt passed, with the last attempt's error and the number of attempts.
        """
        attempt = 1
        while True:
            self.throttle.wait_for_turn()
            try:
                response = request()
                response.raise_for_status()
                return response.json(), attempt
            except requests.RequestException as error:
                status = error.response.status_code if error.response is not None else None
                may_pass = status is None or status in RETRY_STATUSES
                if attempt == self.max_attempts or not may_pass:
                    raise SearchFailed(describe(error), attempt) from error
                logger.warning(
                    f"A search failed ({describe(error)}); attempt {attempt} of {self.max_attempts}"
                )
                time.sleep(min(self.backoff * 2 ** (attempt - 1), 60.0))
                attempt += 1

    def log(self, entry: dict[str, Any]) -> None:
        """Append a search's line to the usage log, if there is one."""
        if self.usage_log is None:
            return
        line = json.dumps({"time": time.time(), "mode": self.mode, **entry})
        with self.log_lock:
            self.usage_log.write(line + "\n")
            self.usage_log.flush()
