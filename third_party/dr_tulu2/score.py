"""Score a BrowseComp run in DR Tulu 2's harness (eval_browsecomp.sh) the way our own eval is scored.

Reads the run's trajectories with DR Tulu 2's loader, so the response judged is the content of the agent's
last turn, if that turn ended the episode cleanly. Writes into the model's folder:

- browsecomp.jsonl: one row per question, in the shape scripts/benchmarks/judge.py reads.
- stats.jsonl: per question, its searches, terminal calls and pages opened, and how the episode ended.
- summary.json: the accuracy once judged.jsonl is there, the calls per question, and the Parallel spend per
  question from the run's usage log. Run this again after judging to add the accuracy.

Usage, in DR Tulu 2's client env:
    python third_party/dr_tulu2/score.py --model_dir out__eval=browsecomp__<tag>/model=<model>__harness=dr-tulu2
"""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from drtulu2.eval.grade import load_native_records

# A URL the agent opened with the terminal's browse command
BROWSE_URL: re.Pattern[str] = re.compile(r"\bbrowse\s+['\"]?(\S+?)['\"]?(?:\s|$)")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, or nothing if it is missing."""
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def read_trace(record: dict[str, Any]) -> dict[str, Any]:
    """Read a record's full trajectory back from its line in the run's artifacts."""
    with open(record["artifact_path"], "rb") as artifact:
        artifact.seek(record["artifact_offset"])
        return json.loads(artifact.readline())["payload"]


def tool_calls(trace: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return each tool call of a trajectory, in order: its name and arguments."""
    calls = []
    for node in trace.get("nodes") or []:
        for call in (node.get("message") or {}).get("tool_calls") or []:
            function = call.get("function") or call
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {"raw": arguments}
            calls.append((function.get("name", "unknown"), arguments))
    return calls


def main(args: argparse.Namespace) -> None:
    """Write the run's dump and per-question stats, and its summary."""
    model_dir = Path(args.model_dir)
    records, _ = load_native_records(model_dir / "run", allow_partial=args.allow_partial)
    dump, stats = [], []
    for record in records:
        counts: Counter[str] = Counter()
        opened = set()
        for name, arguments in tool_calls(read_trace(record)):
            counts[name] += 1
            if name == "webterminal":
                opened |= set(BROWSE_URL.findall(str(arguments.get("command", ""))))
        dump.append(
            {
                "env_extras": {
                    "metadata": {"id": record["query_id"]},
                    "extra_info": {"question": record["question"]},
                    "answer": record["response"],
                    "reward_spec": {"ground_truth": {"target": [record["reference_answer"]]}},
                }
            }
        )
        stats.append(
            {
                "id": record["query_id"],
                "answered": bool(record["response"].strip()),
                "stop_condition": record["stop_condition"],
                "searches": counts["search"],
                "webterminal_calls": counts["webterminal"],
                "pages_opened": len(opened),
            }
        )
    (model_dir / "browsecomp.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dump)
    )
    (model_dir / "stats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stats))

    questions = len(stats)
    judged = read_jsonl(model_dir / "judged.jsonl")
    calls = read_jsonl(model_dir / "web_usage.jsonl")
    search_usd = sum(call.get("price", 0.0) for call in calls)
    summary = {
        "questions": questions,
        "accuracy": round(100 * sum(row["correct"] is True for row in judged) / questions, 2)
        if judged
        else None,
        "answered": sum(row["answered"] for row in stats),
        "searches_per_question": round(statistics.fmean(row["searches"] for row in stats), 2),
        "webterminal_calls_per_question": round(
            statistics.fmean(row["webterminal_calls"] for row in stats), 2
        ),
        "pages_opened_per_question": round(statistics.fmean(row["pages_opened"] for row in stats), 2),
        "failed_calls": sum("error" in call for call in calls),
        "unreadable_pages": sum("unreadable" in call for call in calls),
        "dropped_pages": sum(
            len(call["dropped"]) if call["mode"] == "search" else 1 for call in calls if call.get("dropped")
        ),
        # Served on our GPUs: the model costs nothing per token, so a question costs its searches and page reads
        "search_usd_per_question": round(search_usd / questions, 5),
        "cost_usd_per_question": round(search_usd / questions, 5),
        "stop_conditions": Counter(row["stop_condition"] for row in stats),
    }
    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model_dir", required=True, help="The model's folder of eval_browsecomp.sh.")
    parser.add_argument("--allow_partial", action="store_true", help="Score a run that has not finished.")
    main(parser.parse_args())
