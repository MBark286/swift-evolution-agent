"""FakeReranker: deterministic reordering by hand-assigned scores, no model."""

from __future__ import annotations

from retrieval.dense import ChunkRecord
from retrieval.rerank import FakeReranker


def _record(se_number: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section="Introduction",
        chunk_index=0,
        text=text,
    )


def test_rerank_reorders_by_score() -> None:
    low = _record(1, "low relevance")
    high = _record(2, "high relevance")
    reranker = FakeReranker({"low relevance": 0.1, "high relevance": 0.9})

    reranked = reranker.rerank("q", [low, high])

    assert [chunk.se_number for chunk, _ in reranked] == [2, 1]


def test_rerank_on_empty_candidates_returns_empty() -> None:
    reranker = FakeReranker({})

    assert reranker.rerank("q", []) == []


def test_unscored_candidate_defaults_to_zero() -> None:
    scored = _record(1, "scored")
    unscored = _record(2, "unscored")
    reranker = FakeReranker({"scored": 0.5})

    reranked = reranker.rerank("q", [unscored, scored])

    assert [chunk.se_number for chunk, _ in reranked] == [1, 2]
