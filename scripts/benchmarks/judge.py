#!/usr/bin/env -S uv run python
"""Score a BrowseComp or BrowseComp-Plus eval run the way the benchmark does: accuracy by an LLM judge.

The benchmarks' accuracy is not token F1. A judge model reads the question, the agent's response and the
correct answer, and says whether the response is correct; accuracy is the share of all questions judged
correct. An episode that wrote no answer is incorrect and is not sent to the judge, and a judgement that
cannot be parsed is incorrect too.

Each benchmark has its own grader prompt (GRADER_TEMPLATES). The judge runs through OpenRouter
(OPENROUTER_API_KEY in .env), GPT-6 Luna unless --judge names another model, at the provider's default
settings. BrowseComp-Plus's leaderboard judges with Qwen3-32B, so accuracies by another judge can differ
from its numbers by a point or two.

Usage:
    uv run python scripts/benchmarks/judge.py --benchmark browsecomp \
        --eval_dump out__eval=browsecomp__<tag>/model=<model>/dumped_evals/eval_only/browsecomp.jsonl \
        --out out__eval=browsecomp__<tag>/model=<model>/judged.jsonl

Output:
    <out>   one JSON line per episode: id, response, correct_answer, correct, judgement
    Prints the accuracy in percent, with the counts behind it.
"""

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import litellm
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# The judge, as OpenRouter names it
DEFAULT_JUDGE: str = "openai/gpt-6-luna"
GRADER_TEMPLATES: dict[str, str] = {
    # BrowseComp's GRADER_TEMPLATE (simple-evals' browsecomp_eval.py), without the confidence line at its end,
    # which the grading does not read
    "browsecomp": """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.
""".strip(),
    # BrowseComp-Plus's GRADER_TEMPLATE (scripts_evaluation/evaluate_run.py), character for character. The
    # \x20 is a space that ends a line of the benchmark's, written so that an editor does not strip it.
    "browsecomp_plus": """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response].\x20

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available.
""".strip(),
}
# The patterns for the judge's verdict, tried in this order; the first match counts
CORRECT_PATTERNS: tuple[str, ...] = (
    r"\*\*correct:\*\*\s*(yes|no)",
    r"\*\*correct\*\*:\s*(yes|no)",
    r"correct:\s*(yes|no)",
)


def parse_correct(judgement: str) -> bool | None:
    """Read the judge's verdict.

    Args:
        judgement: The judge's reply.

    Returns:
        Whether it judged the response correct; None if the reply has no verdict.
    """
    for pattern in CORRECT_PATTERNS:
        match = re.search(pattern, judgement, re.IGNORECASE)
        if match:
            return match.group(1).lower() == "yes"
    return None


def ask(prompts: list[str], model: str, workers: int) -> list[str]:
    """Send each prompt to the judge once, through OpenRouter.

    Args:
        prompts: The filled grader templates.
        model: The judge, as OpenRouter names it.
        workers: Concurrent requests.

    Returns:
        The judge's replies; an empty string where its request failed.
    """
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    responses = litellm.batch_completion(
        model=f"openrouter/{model}",
        messages=[[{"role": "user", "content": prompt}] for prompt in prompts],
        max_workers=workers,
        num_retries=3,
    )
    replies = []
    for response in responses:
        try:
            replies.append(response.choices[0].message.content or "")
        except Exception as error:  # noqa: BLE001 (an API error is returned in place of a response)
            logger.warning(f"A judge request failed: {error!r}")
            replies.append("")
    return replies


def judge(prompts: list[str], model: str, workers: int) -> list[str]:
    """Ask the judge about each prompt, then once more about those whose request failed.

    A slow judge times out on a few requests of a large run; a second pass at lower concurrency
    usually gets them through.

    Args:
        prompts: The filled grader templates.
        model: The judge, as OpenRouter names it.
        workers: Concurrent requests.

    Returns:
        The judge's replies; an empty string where both requests failed.
    """
    replies = ask(prompts, model, workers)
    failed = [index for index, reply in enumerate(replies) if not reply]
    if failed:
        logger.info(f"Sending the {len(failed)} failed judge requests again")
        for index, reply in zip(
            failed, ask([prompts[i] for i in failed], model, min(workers, 4)), strict=True
        ):
            replies[index] = reply
    return replies


def main(args: argparse.Namespace) -> None:
    """Judge every episode of the dump, write the judgements, and print the accuracy."""
    load_dotenv()
    with open(args.eval_dump) as file:
        extras = [json.loads(line)["env_extras"] for line in file if line.strip()]
    rows: list[dict[str, Any]] = [
        {
            "id": extra["metadata"]["id"],
            "question": extra["extra_info"]["question"],
            "response": (extra["answer"] or "").strip(),
            "correct_answer": str(extra["reward_spec"]["ground_truth"]["target"][0]),
        }
        for extra in extras
    ]
    answered = [row for row in rows if row["response"]]
    template = GRADER_TEMPLATES[args.benchmark]
    prompts = [
        template.format(
            question=row["question"], response=row["response"], correct_answer=row["correct_answer"]
        )
        for row in answered
    ]
    replies = judge(prompts, args.judge, args.workers)
    for row, reply in zip(answered, replies, strict=True):
        row["judgement"] = reply
        row["correct"] = parse_correct(reply)
    for row in rows:
        row.setdefault("judgement", None)
        row.setdefault("correct", None)  # no answer: incorrect, and never judged
        del row["question"]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    correct = sum(row["correct"] is True for row in rows)
    summary = {
        "accuracy": round(100 * correct / len(rows), 2),
        "questions": len(rows),
        "correct": correct,
        "no_answer": len(rows) - len(answered),
        "unparsed_judgements": sum(row["correct"] is None for row in answered),
        "failed_judge_requests": sum(not row["judgement"] for row in answered),
        "judge": args.judge,
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Accuracy of a BrowseComp or BrowseComp-Plus run, by an LLM judge."
    )
    parser.add_argument(
        "--benchmark", required=True, choices=sorted(GRADER_TEMPLATES), help="Whose grader prompt."
    )
    parser.add_argument("--eval_dump", required=True, help="The eval's dump: one row per episode.")
    parser.add_argument("--out", required=True, help="JSONL file for the per-episode judgements.")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="The judge, as OpenRouter names it.")
    parser.add_argument("--workers", type=int, default=32, help="Concurrent judge requests.")
    main(parser.parse_args())
