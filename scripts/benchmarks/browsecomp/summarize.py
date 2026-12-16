#!/usr/bin/env -S uv run python
"""Summarize a model's BrowseComp run per question: its accuracy, and what each question took.

Reads a model's folder of eval.sh (its episodes, judged.jsonl and web_usage.jsonl) and writes summary.json
beside them, with what a leaderboard plots accuracy against:

- cost_usd_per_question: the searches' price (Parallel's), plus what the model's tokens cost. A model on
  OpenRouter or Tinker costs what the run was billed. A model served here (--model) costs nothing per token,
  so its cost is the searches' alone. Its tokens are still counted, as an API would bill them: each turn's
  prompt whole, so every turn pays for the conversation so far again.
- seconds_per_question: the mean time from an episode's start to its end, as SkyRL measures it. It
  depends on the hardware and on how many episodes share it, so it is only for runs set up alike.

Usage:
    uv run python scripts/benchmarks/browsecomp/summarize.py \
        --model_dir out__eval=browsecomp__<tag>/model=<model> --tokenizer Qwen/Qwen3.5-4B

Output:
    <model_dir>/summary.json, also printed
"""

import argparse
import bisect
import json
from pathlib import Path
from typing import Any

# Where the generation of a turn starts, after the prompt, and where it ends
TURN_START: str = "<|im_start|>assistant\n"
TURN_END: str = "<|im_end|>"
# SkyRL's mean time per episode, among its aggregated metrics
EPISODE_SECONDS_KEY: str = "eval/all/generate/trajectory_time_completion_mean"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, or nothing if it is missing."""
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def find_run(model_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a model folder's episodes and aggregated metrics, from a SkyRL eval or another runner."""
    for run_dir in (model_dir / "dumped_evals" / "eval_only", model_dir):
        dump = run_dir / "browsecomp.jsonl"
        if dump.exists():
            aggregated = read_jsonl(run_dir / "aggregated_results.jsonl")
            return read_jsonl(dump), aggregated[-1] if aggregated else {}
    raise FileNotFoundError(f"No browsecomp.jsonl under {model_dir}")


def load_tokenizer(model: str) -> Any:
    """Load a model's tokenizer from its dir, or from the HuggingFace cache or Hub by its id."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = Path(model) / "tokenizer.json"
    return Tokenizer.from_file(str(path if path.exists() else hf_hub_download(model, "tokenizer.json")))


def billed_tokens(prompt: str, response: str, tokenizer: Any) -> tuple[int, int]:
    """Count an episode's tokens as an API would bill them, from its prompt and its turns as text.

    Args:
        prompt: The episode's first prompt, with the chat template applied.
        response: Everything after it: each turn the model wrote, and the tool outputs between turns.
        tokenizer: A tokenizers.Tokenizer of the model.

    Returns:
        The prompt tokens summed over the turns, each turn's prompt being all the text before it, and the
        tokens the model wrote.
    """
    text = prompt + response
    offsets = [start for start, _ in tokenizer.encode(text, add_special_tokens=False).offsets]
    # The first turn starts right after the prompt; each later one after its turn header
    starts = [len(prompt)]
    position = response.find(TURN_START)
    while position != -1:
        starts.append(len(prompt) + position + len(TURN_START))
        position = response.find(TURN_START, position + 1)
    prompt_tokens = written = 0
    for start in starts:
        end = text.find(TURN_END, start)
        end = len(text) if end == -1 else end + len(TURN_END)
        first = bisect.bisect_left(offsets, start)
        prompt_tokens += first
        written += bisect.bisect_left(offsets, end) - first
    return prompt_tokens, written


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    """Summarize a model's run per question."""
    model_dir = Path(args.model_dir)
    episodes, aggregated = find_run(model_dir)
    judged = read_jsonl(model_dir / "judged.jsonl")
    searches = read_jsonl(model_dir / "web_usage.jsonl")
    questions = len(episodes)

    if all("usage" in episode for episode in episodes):
        # OpenRouter's own counts and price (scripts/eval_api.py)
        prompt_tokens = sum(episode["usage"].get("prompt_tokens", 0) for episode in episodes)
        written = sum(episode["usage"].get("completion_tokens", 0) for episode in episodes)
        model_usd = sum(episode["usage"].get("cost", 0.0) for episode in episodes)
    elif "cost_usd" in aggregated:
        # Tinker's price of the run (scripts/tinker/eval.py)
        prompt_tokens = written = None
        model_usd = aggregated["cost_usd"]
    else:
        tokenizer = load_tokenizer(args.tokenizer)
        counts = [billed_tokens(e["input_prompt"], e["output_response"], tokenizer) for e in episodes]
        prompt_tokens = sum(count[0] for count in counts)
        written = sum(count[1] for count in counts)
        # Served here: no price per token
        model_usd = 0.0
    search_usd = sum(search.get("price", 0.0) for search in searches)

    summary = {
        "questions": questions,
        "accuracy": round(100 * sum(bool(row.get("correct")) for row in judged) / max(1, len(judged)), 2),
        "answered": sum(bool((e["env_extras"].get("answer") or "").strip()) for e in episodes),
        "turns_per_question": round(
            sum(e["env_extras"].get("num_turns") or 0 for e in episodes) / questions, 2
        ),
        "searches_per_question": round(len(searches) / questions, 2),
        "failed_searches": sum("error" in search for search in searches),
        "dropped_pages": sum(len(search.get("dropped", [])) for search in searches),
        "prompt_tokens_per_question": None if prompt_tokens is None else round(prompt_tokens / questions),
        "completion_tokens_per_question": None if written is None else round(written / questions),
        "search_usd_per_question": round(search_usd / questions, 5),
        "model_usd_per_question": round(model_usd / questions, 5),
        "cost_usd_per_question": round((search_usd + model_usd) / questions, 5),
        "seconds_per_question": aggregated.get(EPISODE_SECONDS_KEY),
    }
    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize a model's BrowseComp run per question.")
    parser.add_argument("--model_dir", required=True, help="The model's folder of eval.sh.")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="For a model served here: its HuggingFace id or dir, to count tokens.",
    )
    print(json.dumps(summarize(parser.parse_args())))
