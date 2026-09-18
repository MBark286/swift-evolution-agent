"""Reciprocal Rank Fusion arithmetic."""

from __future__ import annotations

from retrieval.dense import ChunkRecord
from retrieval.fusion import reciprocal_rank_fusion


def _record(se_number: int) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section="Introduction",
        chunk_index=0,
        text=f"text {se_number}",
    )


def test_agreement_across_both_rankings_wins() -> None:
    a, b, c = _record(1), _record(2), _record(3)
    dense_ranking = [a, b, c]
    bm25_ranking = [a, c, b]

    fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking])

    assert fused[0].chunk.se_number == 1


def test_a_chunk_missing_from_one_ranking_still_gets_fused_in() -> None:
    a, b = _record(1), _record(2)
    dense_ranking = [a, b]
    bm25_ranking = [b]

    fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking])

    identities = [f.chunk.se_number for f in fused]
    assert set(identities) == {1, 2}
    # b is ranked first by both signals combined (2nd in dense + 1st in bm25);
    # a is only ranked at all by dense.
    assert fused[0].chunk.se_number == 2


def test_empty_rankings_produce_no_results() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


def test_a_single_ranking_is_fused_unchanged_in_order() -> None:
    a, b, c = _record(1), _record(2), _record(3)

    fused = reciprocal_rank_fusion([[a, b, c]])

    assert [f.chunk.se_number for f in fused] == [1, 2, 3]
