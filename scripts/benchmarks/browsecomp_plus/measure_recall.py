#!/usr/bin/env -S uv run python
"""Measure what a search agent was shown on BrowseComp-Plus: the evidence recall of an eval run's episodes.

An episode's evidence recall is the share of its question's evidence documents that any of its searches
returned; gold recall is the same for the gold documents, which hold the final answer. Each row of the
eval dump has the episode's search queries and its question's evidence and gold documents (under
env_extras); the retrieval MCP server's search log (search_log=<path>) has the documents each query
returned. The two are joined on the query, which the server answers the same way every time.

Usage:
    uv run python scripts/benchmarks/browsecomp_plus/measure_recall.py \
        --eval_dump out__eval=browsecomp-plus__<tag>/model=<model>/dumped_evals/eval_only/browsecomp_plus.jsonl \
        --search_log logs/browsecomp-plus__<tag>.search.jsonl \
        --out out__eval=browsecomp-plus__<tag>/model=<model>/recall.jsonl

Output:
    <out>   one JSON line per episode: id, searches, evidence_recall, gold_recall
    Prints the run's means as JSON, with the share of queries missing from the log (0 for a log that
    covers the run).
"""

import argparse
import json
import statistics
from pathlib import Path


def recall(found: set[str], wanted: list[str]) -> float | None:
    """The share of the wanted documents that were found; None if no document is wanted."""
    return len(found & set(wanted)) / len(wanted) if wanted else None


def main(args: argparse.Namespace) -> None:
    """Join the episodes' queries with the search log, and write and print the recall."""
    with open(args.search_log) as file:
        docids_of_query = {entry["query"]: entry["docids"] for entry in map(json.loads, file)}
    with open(args.eval_dump) as file:
        extras = [json.loads(line)["env_extras"] for line in file if line.strip()]
    rows = []
    missing = total = 0
    for extra in extras:
        found: set[str] = set()
        for query in extra["search_queries"]:
            total += 1
            if query in docids_of_query:
                found.update(docids_of_query[query])
            else:
                missing += 1
        metadata = extra["metadata"]
        rows.append(
            {
                "id": metadata["id"],
                "searches": len(extra["search_queries"]),
                "evidence_recall": recall(found, [str(d) for d in metadata.get("evidence_docids") or []]),
                "gold_recall": recall(found, [str(d) for d in metadata.get("gold_docids") or []]),
            }
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(row) + "\n" for row in rows))

    def mean(key: str) -> float:
        """A column's mean over the episodes that have it."""
        return round(statistics.fmean(row[key] for row in rows if row[key] is not None), 4)

    summary = {
        "episodes": len(rows),
        "evidence_recall": mean("evidence_recall"),
        "gold_recall": mean("gold_recall"),
        "searches_per_episode": mean("searches"),
        "queries_missing_from_log": round(missing / total, 4) if total else 0.0,
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evidence recall of an eval run on BrowseComp-Plus.")
    parser.add_argument("--eval_dump", required=True, help="The eval's dump: one row per episode.")
    parser.add_argument("--search_log", required=True, help="The retrieval MCP server's search log.")
    parser.add_argument("--out", required=True, help="JSONL file for the per-episode recall.")
    main(parser.parse_args())
