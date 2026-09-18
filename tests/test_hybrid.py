"""HybridRetriever wiring: FakeEmbedder + real BM25Index + FakeReranker, so the
fusion/rerank pipeline is exercised deterministically, no model or network."""

from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from retrieval.bm25 import BM25Index
from retrieval.dense import ChunkRecord, DenseRetriever
from retrieval.embeddings import FakeEmbedder
from retrieval.hybrid import HybridRetriever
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


def _hybrid(tmp_path: Path, vectors: dict[str, list[float]], reranker_scores: dict[str, float]):
    dense = DenseRetriever(
        FakeEmbedder(vectors, dimension=2), QdrantClient(path=str(tmp_path / "q"))
    )
    bm25 = BM25Index()
    reranker = FakeReranker(reranker_scores)
    return HybridRetriever(dense, bm25, reranker, fusion_candidates=10)


def test_search_before_build_raises(tmp_path: Path) -> None:
    hybrid = _hybrid(tmp_path, {}, {})

    with pytest.raises(RuntimeError):
        hybrid.search("q", k=5)


def test_reranker_has_final_say_over_the_fused_candidate_pool(tmp_path: Path) -> None:
    # Both records reach the reranker (fusion_candidates=10 exceeds the corpus
    # size, so fusion can't drop either) - this only checks that the reranker's
    # own scores decide the final order, not that fusion itself is correct.
    # reciprocal_rank_fusion's own arithmetic is unit-tested in test_fusion.py;
    # test_fusion_lets_a_cross_confirmed_chunk_survive_the_cutoff below is what
    # exercises fusion's effect on this pipeline's candidate cutoff.
    records = [
        _record(1, "the real answer about actor executors"),
        _record(2, "actor isolation is mentioned here only in passing"),
    ]
    vectors = {
        "the real answer about actor executors": [1.0, 0.0],
        "actor isolation is mentioned here only in passing": [0.0, 1.0],
        "actor isolation": [1.0, 0.0],
    }
    reranker_scores = {
        "the real answer about actor executors": 0.9,
        "actor isolation is mentioned here only in passing": 0.1,
    }
    hybrid = _hybrid(tmp_path, vectors, reranker_scores)
    hybrid.build(records)

    results = hybrid.search("actor isolation", k=2)

    assert results[0].chunk.se_number == 1


def test_fusion_lets_a_cross_confirmed_chunk_survive_the_cutoff(tmp_path: Path) -> None:
    # fusion_candidates=1 keeps only the single top-fused chunk; the reranker
    # gives every surviving candidate the SAME score, so which one chunk makes
    # it through is decided entirely by reciprocal_rank_fusion, not by rerank.
    # "agreed" is a top match for both dense and bm25; "dense_favorite" and
    # "bm25_favorite" are each a top-1 for only one signal - RRF must still
    # rank "agreed" highest for it to be the sole survivor.
    agreed = _record(1, "zeta gamma common")
    dense_favorite = _record(2, "totally different content")
    bm25_favorite = _record(3, "zeta gamma exclusive")
    vectors = {
        "zeta gamma common": [1.0, 0.0],
        "totally different content": [0.99, 0.14],
        "zeta gamma exclusive": [-1.0, 0.0],
        "zeta gamma": [1.0, 0.0],
    }
    reranker_scores = {
        "zeta gamma common": 1.0,
        "totally different content": 1.0,
        "zeta gamma exclusive": 1.0,
    }
    dense = DenseRetriever(
        FakeEmbedder(vectors, dimension=2), QdrantClient(path=str(tmp_path / "q"))
    )
    hybrid = HybridRetriever(dense, BM25Index(), FakeReranker(reranker_scores), fusion_candidates=1)
    hybrid.build([agreed, dense_favorite, bm25_favorite])

    results = hybrid.search("zeta gamma", k=1)

    assert [r.chunk.se_number for r in results] == [1]


def test_search_respects_k_limit(tmp_path: Path) -> None:
    records = [_record(i, f"text number {i}") for i in range(5)]
    vectors = {f"text number {i}": [float(i), 0.0] for i in range(5)}
    vectors["query"] = [2.0, 0.0]
    reranker_scores = {f"text number {i}": float(i) for i in range(5)}
    hybrid = _hybrid(tmp_path, vectors, reranker_scores)
    hybrid.build(records)

    results = hybrid.search("query", k=2)

    assert len(results) == 2


def test_k_larger_than_fusion_candidates_still_returns_k_results(tmp_path: Path) -> None:
    # fusion_candidates defaults to 20 in _hybrid; requesting more than that
    # from a large-enough corpus must not silently cap the result below k.
    records = [_record(i, f"text number {i}") for i in range(30)]
    vectors = {f"text number {i}": [float(i), 0.0] for i in range(30)}
    vectors["query"] = [15.0, 0.0]
    reranker_scores = {f"text number {i}": float(i) for i in range(30)}
    hybrid = _hybrid(tmp_path, vectors, reranker_scores)
    hybrid.build(records)

    results = hybrid.search("query", k=25)

    assert len(results) == 25


def test_failed_rebuild_makes_search_raise_instead_of_mixing_stale_state(tmp_path: Path) -> None:
    vectors = {"first": [1.0, 0.0], "second": [0.0, 1.0], "query": [1.0, 0.0]}
    dense = DenseRetriever(
        FakeEmbedder(vectors, dimension=2), QdrantClient(path=str(tmp_path / "q"))
    )

    class _RaisingBM25(BM25Index):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def build(self, records: list[ChunkRecord]) -> None:
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("simulated bm25 failure on rebuild")
            super().build(records)

    hybrid = HybridRetriever(dense, _RaisingBM25(), FakeReranker({}))
    hybrid.build([_record(1, "first")])
    with pytest.raises(RuntimeError, match="simulated bm25 failure"):
        hybrid.build([_record(2, "second")])

    with pytest.raises(RuntimeError, match="called before build"):
        hybrid.search("query", k=5)


def test_build_on_empty_records_does_not_crash(tmp_path: Path) -> None:
    hybrid = _hybrid(tmp_path, {}, {})

    hybrid.build([])

    assert hybrid.search("anything", k=5) == []
