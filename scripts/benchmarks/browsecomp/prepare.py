#!/usr/bin/env -S uv run python
"""Prepare the BrowseComp evaluation set: 1,266 questions that are answered from the live web.

Downloads the benchmark's file from OpenAI's simple-evals, decrypts each question and answer with the
row's canary, and writes tasks/validation.jsonl into --data_dir, in the file's order. BrowseComp has no
corpus: an agent answers it with a search tool over the web (the web_parallel retriever, through eval.sh
beside this script).

Usage:
    uv run python scripts/benchmarks/browsecomp/prepare.py --data_dir data/browsecomp
    uv run python scripts/skyrl/prepare_data.py --data_dir data/browsecomp --env terminal

Output (written into --data_dir):
    browse_comp_test_set.csv  the benchmark's file, as downloaded (encrypted)
    tasks/validation.jsonl    the decrypted questions; a task's id is its row in the file
"""

import argparse
import base64
import csv
import hashlib
import logging
from pathlib import Path

import requests

from phantom_envs._types import Task
from phantom_envs.tasks import write_tasks

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CSV_URL: str = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
CSV_NAME: str = "browse_comp_test_set.csv"
DATA_SOURCE: str = "browsecomp"


def derive_key(password: str, length: int) -> bytes:
    """Derive a repeating XOR key from a password via SHA-256, as simple-evals does.

    Args:
        password: The row's canary.
        length: Required key length in bytes.

    Returns:
        The key, repeated and truncated to length.
    """
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt_string(ciphertext_b64: str, password: str) -> str:
    """Decrypt one base64-encoded, XOR-encrypted field of the benchmark's file.

    Args:
        ciphertext_b64: The encrypted field.
        password: The row's canary.

    Returns:
        The plain text.
    """
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key, strict=True)).decode()


def download_csv(data_dir: Path) -> Path:
    """Download the benchmark's file into the data dir, unless it is there already.

    Args:
        data_dir: The data dir.

    Returns:
        The file's path.
    """
    path = data_dir / CSV_NAME
    if not path.exists():
        logger.info(f"Downloading {CSV_URL}")
        response = requests.get(CSV_URL, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    logger.info(f"{path}: sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return path


def load_tasks(csv_path: Path) -> list[Task]:
    """Read and decrypt the benchmark's questions.

    Args:
        csv_path: The benchmark's file, with the columns problem, answer, problem_topic and canary.

    Returns:
        One task per row, in the file's order; its metadata keeps the row and the question's topic.
    """
    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    tasks = []
    for index, row in enumerate(rows):
        question = decrypt_string(row["problem"], row["canary"])
        answer = decrypt_string(row["answer"], row["canary"])
        metadata = {"id": str(index), "problem_topic": row.get("problem_topic")}
        tasks.append(Task(str(index), DATA_SOURCE, question, [answer], metadata))
    return tasks


def main(args: argparse.Namespace) -> None:
    """Build tasks/validation.jsonl for BrowseComp."""
    data_dir = Path(args.data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(download_csv(data_dir))
    write_tasks(data_dir, "validation", tasks)
    logger.info(f"Wrote {len(tasks)} questions to {data_dir}; sample answer: {tasks[0].answers[0][:80]!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the BrowseComp evaluation set.")
    parser.add_argument("--data_dir", required=True, help="Directory for outputs.")
    main(parser.parse_args())
