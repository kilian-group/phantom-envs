#!/usr/bin/env -S uv run python
"""Import BrowseComp-Plus's published Qwen3-Embedding-8B index as the qwen3-8b retriever's index.

The benchmark hosts the document embeddings its leaderboard runs search (Tevatron/browsecomp-plus-indexes
on HuggingFace). Searching the same embeddings, rather than ones encoded again here, makes a run
comparable to the leaderboard's. This script reorders them to the rows of the data dir's corpus.jsonl
and writes the files that phantom_envs/retriever/build_index.py would: the index a DenseRetriever reads,
and the embeddings beside it.

The shards are Tevatron pickles of (embeddings, docids). They are read with an unpickler that only
builds numpy arrays, so a shard cannot run code.

Usage:
    hf download Tevatron/browsecomp-plus-indexes --repo-type dataset --include "qwen3-embedding-8b/*" \
        --local-dir data/browsecomp-plus/official
    uv run --with faiss-cpu==1.12.0 python scripts/benchmarks/browsecomp_plus/import_index.py \
        --shards "data/browsecomp-plus/official/qwen3-embedding-8b/corpus.shard*.pkl" \
        --data_dir data/browsecomp-plus

Output (written into --data_dir):
    qwen3-8b_embeddings.mmap   the embeddings, float32, one row per corpus document
    qwen3-8b_Flat.index        a flat FAISS inner-product index over them
"""

import argparse
import glob
import logging
import pickle
from pathlib import Path

import faiss
import numpy as np

from phantom_envs.retriever.base import load_corpus
from phantom_envs.retriever.encoders import index_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ENCODER: str = "qwen3-8b"
# What a pickled numpy array is rebuilt from, under numpy's old and new module names
ARRAY_GLOBALS: set[tuple[str, str]] = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class ArrayUnpickler(pickle.Unpickler):
    """Unpickles plain containers and numpy arrays, and refuses everything else."""

    def find_class(self, module: str, name: str) -> object:
        """Return a global that the pickle names, if it is one that rebuilds a numpy array.

        Raises:
            pickle.UnpicklingError: For any other global.
        """
        if (module, name) not in ARRAY_GLOBALS:
            raise pickle.UnpicklingError(f"The shard asks for {module}.{name}, which is not part of an array")
        return super().find_class(module, name)


def load_shard(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Load one shard.

    Args:
        path: A Tevatron pickle of (embeddings, docids).

    Returns:
        The (documents, dim) embeddings and each row's docid.
    """
    with open(path, "rb") as file:
        embeddings, docids = ArrayUnpickler(file).load()
    return np.asarray(embeddings, dtype="float32"), [str(docid) for docid in docids]


def main(args: argparse.Namespace) -> None:
    """Load the shards, order their rows as the corpus, and write the embeddings and the index."""
    data_dir = Path(args.data_dir)
    row_of_docid = {docid: row for row, docid in enumerate(load_corpus(data_dir)["id"])}
    # The shards' rows are gathered on disk, in corpus order, before the output files are written
    staging_path = data_dir / f"{ENCODER}_embeddings.npy.tmp"
    embeddings: np.memmap | None = None
    filled = np.zeros(len(row_of_docid), dtype=bool)
    for path in sorted(glob.glob(args.shards)):
        shard, docids = load_shard(path)
        logger.info(f"{path}: {shard.shape[0]} documents of dim {shard.shape[1]}")
        if embeddings is None:
            embeddings = np.lib.format.open_memmap(
                staging_path, mode="w+", dtype="float32", shape=(len(row_of_docid), shard.shape[1])
            )
        rows = np.array([row_of_docid[docid] for docid in docids])
        embeddings[rows] = shard
        filled[rows] = True
    if embeddings is None or not filled.all():
        raise SystemExit(
            f"The shards cover {int(filled.sum())} of the corpus's {len(row_of_docid)} documents"
        )
    # A DenseRetriever normalizes its queries, so the documents' norms should all be 1 too
    norms = np.linalg.norm(embeddings[:1000], axis=1)
    logger.info(f"Embedding norms of the first rows: {norms.min():.3f} to {norms.max():.3f}")
    np.asarray(embeddings).tofile(data_dir / f"{ENCODER}_embeddings.mmap")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings))
    faiss.write_index(index, str(index_path(data_dir, ENCODER)))
    staging_path.unlink()
    logger.info(f"Wrote {index_path(data_dir, ENCODER)}: {index.ntotal} vectors of dim {index.d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Import BrowseComp-Plus's published Qwen3-Embedding-8B index."
    )
    parser.add_argument("--shards", required=True, help="Glob of the index's pickle shards.")
    parser.add_argument(
        "--data_dir", required=True, help="Dir with corpus.jsonl; the index is written into it."
    )
    main(parser.parse_args())
