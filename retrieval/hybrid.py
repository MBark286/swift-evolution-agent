"""Hybrid retrieval: BM25 + dense fused with RRF, then cross-encoder reranked.

docs/SPEC.md section 3.2. search() raises RuntimeError before build(), like
DenseRetriever and BM25Index. build() marks the retriever un-built for the
duration of a (re)build: a failure partway through a rebuild is loud
(search() raises) rather than silently mixing an updated sub-index with a
stale one. It does not roll back a sub-index that already succeeded before
the other failed - each sub-index keeps its own prior state on its own
failure (see DenseRetriever.build(), BM25Index.build()), but the pair as a
whole is not restored to its exact previous combination.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bm25 import BM25Index
from .dense import ChunkRecord, DenseRetriever
from .fusion import reciprocal_rank_fusion
from .rerank import Reranker


@dataclass(frozen=True)
class HybridResult:
    chunk: ChunkRecord
    score: float


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Index,
        reranker: Reranker,
        fusion_candidates: int = 20,
    ) -> None:
        self._dense = dense
        self._bm25 = bm25
        self._reranker = reranker
        self._fusion_candidates = fusion_candidates
        self._built = False

    def build(self, records: list[ChunkRecord]) -> None:
        self._built = False
        self._dense.build(records)
        self._bm25.build(records)
        self._built = True

    def search(self, query: str, k: int = 5) -> list[HybridResult]:
        if not self._built:
            raise RuntimeError("HybridRetriever.search() called before build()")

        n = max(self._fusion_candidates, k)
        dense_ranking = [result.chunk for result in self._dense.search(query, k=n)]
        bm25_ranking = [result.chunk for result in self._bm25.search(query, k=n)]
        fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking])
        candidates = [result.chunk for result in fused[:n]]

        reranked = self._reranker.rerank(query, candidates)
        return [HybridResult(chunk=chunk, score=score) for chunk, score in reranked[:k]]
