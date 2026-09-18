"""Reciprocal Rank Fusion: combine several ranked lists into one.

Fuses by rank position, not raw score - BM25 scores and cosine similarities
live on different, incomparable scales, so combining them directly would
need ad-hoc normalization. RRF sidesteps that: only where each list ranked
a chunk matters.
"""

from __future__ import annotations

from dataclasses import dataclass

from .dense import ChunkRecord


@dataclass(frozen=True)
class FusedResult:
    chunk: ChunkRecord
    score: float


def _identity(chunk: ChunkRecord) -> tuple[str, int]:
    return (chunk.filename, chunk.chunk_index)


def reciprocal_rank_fusion(rankings: list[list[ChunkRecord]], k: int = 60) -> list[FusedResult]:
    """rankings: one ordered chunk list per retrieval method. k dampens the weight
    of low ranks (RRF's usual default of 60)."""
    scores: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], ChunkRecord] = {}

    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            identity = _identity(chunk)
            scores[identity] = scores.get(identity, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(identity, chunk)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [FusedResult(chunk=chunks[identity], score=score) for identity, score in ordered]
