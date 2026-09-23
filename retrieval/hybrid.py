"""Hybrid retrieval: BM25 + dense fused with RRF, then cross-encoder reranked.

search() raises RuntimeError before build(), like DenseRetriever and
BM25Index. build() marks the retriever un-built for the
duration of a (re)build: a failure partway through a rebuild is loud
(search() raises) rather than silently mixing an updated sub-index with a
stale one. It does not roll back a sub-index that already succeeded before
the other failed - each sub-index keeps its own prior state on its own
failure (see DenseRetriever.build(), BM25Index.build()), but the pair as a
whole is not restored to its exact previous combination.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .bm25 import BM25Index
from .dense import ChunkRecord, DenseRetriever, Vectors
from .fusion import reciprocal_rank_fusion
from .rerank import Reranker
from .se_lookup import extract_se_numbers


@dataclass(frozen=True)
class HybridResult:
    chunk: ChunkRecord
    score: float


def _diverse_pool(ranked: list[ChunkRecord], size: int, max_per_proposal: int) -> list[ChunkRecord]:
    """The top `size` chunks in rank order, taking at most `max_per_proposal`
    from any one proposal.

    Taking the top `size` outright lets one long proposal own the whole pool:
    measured on the real corpus, "What is typed throws in Swift?" filled 52 of
    60 slots with SE-0413 alone, leaving only 4 distinct proposals for the
    reranker to choose between. Chunk count is not relevance - a 116-chunk
    proposal simply gets more lottery tickets than a 5-chunk one - and
    grouping the *results* per proposal afterwards cannot recover a proposal
    that never entered the pool."""
    pool: list[ChunkRecord] = []
    taken: Counter[str] = Counter()
    for chunk in ranked:
        if taken[chunk.filename] >= max_per_proposal:
            continue
        pool.append(chunk)
        taken[chunk.filename] += 1
        if len(pool) == size:
            break
    return pool


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Index,
        reranker: Reranker,
        fusion_candidates: int = 60,
        max_chunks_per_proposal: int = 10,
        branch_depth: int = 200,
    ) -> None:
        self._dense = dense
        self._bm25 = bm25
        self._reranker = reranker
        self._fusion_candidates = fusion_candidates
        self._max_chunks_per_proposal = max_chunks_per_proposal
        self._branch_depth = branch_depth
        self._built = False
        self._by_se_number: dict[int, list[ChunkRecord]] = {}

    def build(
        self,
        records: list[ChunkRecord],
        vectors: Vectors | None = None,
    ) -> None:
        """`vectors` are the corpus embeddings, computed ahead of time; see
        DenseRetriever.build()."""
        self._built = False
        self._dense.build(records, vectors)
        self._bm25.build(records)
        by_se_number: dict[int, list[ChunkRecord]] = {}
        for record in records:
            if record.se_number is not None:
                by_se_number.setdefault(record.se_number, []).append(record)
        self._by_se_number = by_se_number
        self._built = True

    def search(self, query: str, k: int = 5) -> list[HybridResult]:
        if not self._built:
            raise RuntimeError("HybridRetriever.search() called before build()")

        n = max(self._fusion_candidates, k)
        # How deep each branch fetches is deliberately NOT the pool size. With
        # both equal to 60, a branch whose top 60 is 52 chunks of one proposal
        # has really only surfaced ~8 proposals, and no amount of capping
        # downstream can add a proposal neither branch returned. Fetching
        # deeper is nearly free (vector/BM25 search, no model); only the
        # reranker's input stays bounded at n.
        depth = max(self._branch_depth, n)
        dense_ranking = [result.chunk for result in self._dense.search(query, k=depth)]
        bm25_ranking = [result.chunk for result in self._bm25.search(query, k=depth)]
        fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking])
        candidates = _diverse_pool(
            [result.chunk for result in fused], n, self._max_chunks_per_proposal
        )

        # BM25/dense can't reliably find a proposal by its own number (see
        # se_lookup module docstring) - if the query names one directly,
        # guarantee its chunks reach the reranker instead of relying on
        # fusion to have found them by chance.
        named_chunks = [
            chunk
            for se_number in extract_se_numbers(query)
            for chunk in self._by_se_number.get(se_number, [])
        ]
        if named_chunks:
            already_present = set(candidates)
            candidates.extend(c for c in named_chunks if c not in already_present)

        reranked = self._reranker.rerank(query, candidates)

        # One result per proposal, represented by its single best-scoring
        # chunk - without this, a proposal with several relevant sections
        # can fill the entire top-k itself (measured: one comparison
        # question's top-5 was five sections of the same proposal, leaving
        # the second proposal the question named out of the top-10
        # entirely). This bounds the *output*; _diverse_pool bounds the
        # *pool* it is chosen from. Both are needed: grouping alone still
        # leaves a proposal that never entered the pool unreachable.
        best_per_proposal: dict[str, tuple[ChunkRecord, float]] = {}
        for chunk, score in reranked:
            current = best_per_proposal.get(chunk.filename)
            if current is None or score > current[1]:
                best_per_proposal[chunk.filename] = (chunk, score)
        grouped = sorted(best_per_proposal.values(), key=lambda pair: pair[1], reverse=True)

        return [HybridResult(chunk=chunk, score=score) for chunk, score in grouped[:k]]
