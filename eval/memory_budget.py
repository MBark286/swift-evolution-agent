"""How much memory each part of retrieval needs, measured where it will run.

Run as: python -m eval.memory_budget <chunks.jsonl> {lean,bm25,hybrid,full}

    lean    embedder + chunk records + a numpy vector store
    bm25    lean + the BM25 index
    hybrid  the production retriever without the cross-encoder: BM25 + dense
            in a Qdrant in-memory collection, RRF order standing in for the
            reranker
    full    the production configuration, cross-encoder included

Prints resident set size after every construction step and after one query,
then peak RSS at the end. Run it under a hard memory limit, for example
`docker run --memory=512m`, and an exit code of 137 is the answer: the
kernel killed it. Every figure printed before that is where the budget went.
The difference between two modes is the cost of what the larger one adds.

The corpus vectors are zeros. Embedding 11493 chunks takes ten minutes and
does not change what the vectors weigh, and this measures weight, not
relevance. Queries are embedded for real, since a hosted app would do that per request.
"""

from __future__ import annotations

import gc
import resource
import sys
from pathlib import Path

import numpy as np

from retrieval.dense import ChunkRecord, load_chunk_records
from retrieval.embeddings import FastEmbedEmbedder

DIMENSION = 384
MODES = ("lean", "bm25", "hybrid", "full")
QUERY = "Why can't actors call their own instance methods within their initializers?"


def _rss_mib() -> tuple[float, float]:
    """(current, peak) resident set size in MiB. Linux reports kilobytes in
    ru_maxrss and current RSS only in /proc; macOS reports bytes and no /proc."""
    gc.collect()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    current_mib = peak_mib
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                current_mib = int(line.split()[1]) / 1024
    return current_mib, peak_mib


class _ZeroCorpusEmbedder(FastEmbedEmbedder):
    """Real model, real query embeddings, zero corpus vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        if len(texts) == 1:
            return super().embed(texts)
        return np.zeros((len(texts), DIMENSION), dtype=np.float32).tolist()


class _FusionOrder:
    """Keeps the order RRF produced, so `hybrid` measures retrieval without the reranker."""

    def rerank(self, query: str, candidates: list[ChunkRecord]) -> list[tuple[ChunkRecord, float]]:
        return [(c, float(len(candidates) - i)) for i, c in enumerate(candidates)]


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2 or args[1] not in MODES:
        print(__doc__)
        return 2
    chunks_path, mode = Path(args[0]), args[1]

    def mark(label: str) -> None:
        current, peak = _rss_mib()
        print(f"{label:<48} rss {current:7.1f} MiB   peak {peak:7.1f} MiB", flush=True)

    print(f"mode: {mode}   platform: {sys.platform}", flush=True)
    mark("interpreter and imports")

    records = load_chunk_records(chunks_path)
    mark(f"{len(records)} chunk records")

    embedder = _ZeroCorpusEmbedder()
    embedder.embed_query("warm up the session")
    mark("bge-small embedder loaded, one query embedded")

    if mode in ("lean", "bm25"):
        vectors = np.zeros((len(records), DIMENSION), dtype=np.float32)
        mark(f"numpy vectors {vectors.shape}")
        if mode == "bm25":
            from retrieval.bm25 import BM25Index

            index = BM25Index()
            index.build(records)
            mark("BM25 index built")
            index.search(QUERY, k=5)
        query = np.asarray(embedder.embed_query(QUERY), dtype=np.float32)
        top = np.argsort(vectors @ query)[-5:]
        mark(f"one query, top {len(top)}")
    else:
        from qdrant_client import QdrantClient

        from retrieval.bm25 import BM25Index
        from retrieval.dense import DenseRetriever
        from retrieval.hybrid import HybridRetriever

        reranker: object
        if mode == "full":
            from retrieval.rerank import CrossEncoderReranker

            reranker = CrossEncoderReranker()
            mark("cross-encoder loaded")
        else:
            reranker = _FusionOrder()

        retriever = HybridRetriever(
            DenseRetriever(embedder, QdrantClient(location=":memory:")),
            BM25Index(),
            reranker,  # type: ignore[arg-type]
        )
        retriever.build(records)
        mark("BM25 and Qdrant in-memory collection built")
        results = retriever.search(QUERY, k=5)
        mark(f"one hybrid query, {len(results)} results")

    _, peak = _rss_mib()
    print(f"\n{mode}: peak {peak:.1f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
