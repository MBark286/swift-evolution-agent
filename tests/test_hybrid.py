"""HybridRetriever wiring: FakeEmbedder + real BM25Index + FakeReranker, so the
fusion/rerank pipeline is exercised deterministically, no model or network."""

from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from retrieval.bm25 import BM25Index
from retrieval.dense import ChunkRecord, DenseRetriever, context_header
from retrieval.embeddings import FakeEmbedder
from retrieval.hybrid import HybridRetriever, _diverse_pool
from retrieval.rerank import FakeReranker


def _indexed(record: ChunkRecord) -> str:
    """The exact string DenseRetriever.build() embeds for a record."""
    return f"{context_header(record)}\n{record.text}"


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
        _indexed(agreed): [1.0, 0.0],
        _indexed(dense_favorite): [0.99, 0.14],
        _indexed(bm25_favorite): [-1.0, 0.0],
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


def test_naming_an_se_number_directly_surfaces_it_even_if_fusion_never_would(
    tmp_path: Path,
) -> None:
    # named's own text has zero lexical/semantic overlap with the query - a
    # real proposal never repeats its own SE number in its body (see
    # se_lookup's docstring) - so neither dense nor bm25 would ever rank it
    # inside fusion_candidates=1 on their own. The reranker gives it the
    # top score once it actually sees it, proving it reached the candidate
    # pool through the exact-match shortcut, not through fusion.
    named = _record(296, "completely unrelated filler text about nothing in particular")
    decoy = _record(1, "async await asynchronous functions concurrency")
    vectors = {
        "completely unrelated filler text about nothing in particular": [-1.0, 0.0],
        "async await asynchronous functions concurrency": [1.0, 0.0],
        "What does SE-0296 introduce to Swift?": [1.0, 0.0],
    }
    reranker_scores = {
        "completely unrelated filler text about nothing in particular": 1.0,
        "async await asynchronous functions concurrency": 0.1,
    }
    hybrid = HybridRetriever(
        DenseRetriever(FakeEmbedder(vectors, dimension=2), QdrantClient(path=str(tmp_path / "q"))),
        BM25Index(),
        FakeReranker(reranker_scores),
        fusion_candidates=1,
    )
    hybrid.build([named, decoy])

    results = hybrid.search("What does SE-0296 introduce to Swift?", k=1)

    assert results[0].chunk.se_number == 296


def test_one_proposal_with_several_relevant_sections_does_not_fill_the_whole_top_k(
    tmp_path: Path,
) -> None:
    # dominant's 3 sections all outscore the only section relevant_other has -
    # without grouping, k=2 would be two sections of the same proposal,
    # exactly the measured real failure (one comparison question's top-5
    # was five sections of one proposal, leaving the second proposal the
    # question named out of the top-10 entirely). Distinct chunk_index per
    # section matters: reciprocal_rank_fusion identifies a chunk by
    # (filename, chunk_index), like real ingest output does - three
    # sections sharing chunk_index=0 would collide there before reaching
    # the reranker at all, which isn't the scenario this test is for.
    dominant_a = ChunkRecord(1, "0001-x.md", "Proposal 1", "A", 0, "dominant section A")
    dominant_b = ChunkRecord(1, "0001-x.md", "Proposal 1", "B", 1, "dominant section B")
    dominant_c = ChunkRecord(1, "0001-x.md", "Proposal 1", "C", 2, "dominant section C")
    relevant_other = _record(2, "the other proposal's one relevant section")
    vectors = {
        "dominant section A": [1.0, 0.0],
        "dominant section B": [1.0, 0.0],
        "dominant section C": [1.0, 0.0],
        "the other proposal's one relevant section": [1.0, 0.0],
        "query": [1.0, 0.0],
    }
    reranker_scores = {
        "dominant section A": 0.9,
        "dominant section B": 0.8,
        "dominant section C": 0.7,
        "the other proposal's one relevant section": 0.5,
    }
    hybrid = _hybrid(tmp_path, vectors, reranker_scores)
    hybrid.build([dominant_a, dominant_b, dominant_c, relevant_other])

    results = hybrid.search("query", k=2)

    assert [r.chunk.se_number for r in results] == [1, 2]
    assert results[0].chunk.text == "dominant section A"  # the best of proposal 1's three


def test_pool_cap_lets_lower_ranked_proposals_in_instead_of_one_proposals_tail() -> None:
    # The measured real failure: "What is typed throws in Swift?" filled 52 of
    # 60 pool slots with SE-0413 alone, leaving only 4 distinct proposals for
    # the reranker to choose between. Uncapped, the top-5 here is five chunks
    # of proposal 1 and proposals 2-4 are never scored at all.
    ranked = [ChunkRecord(1, "0001-x.md", "A", f"S{i}", i, f"a{i}") for i in range(10)]
    ranked += [ChunkRecord(n, f"{n:04d}-x.md", "X", "S0", 0, f"x{n}") for n in (2, 3, 4)]

    uncapped = _diverse_pool(ranked, size=5, max_per_proposal=99)
    capped = _diverse_pool(ranked, size=5, max_per_proposal=2)

    assert {c.se_number for c in uncapped} == {1}
    assert [c.se_number for c in capped] == [1, 1, 2, 3, 4]


def test_pool_cap_never_returns_more_than_size() -> None:
    ranked = [ChunkRecord(n, f"{n:04d}-x.md", "X", "S0", 0, f"x{n}") for n in range(20)]

    assert len(_diverse_pool(ranked, size=5, max_per_proposal=3)) == 5


def test_pool_cap_keeps_rank_order_within_a_proposal() -> None:
    ranked = [
        ChunkRecord(1, "0001-x.md", "A", "S0", 0, "best of A"),
        ChunkRecord(1, "0001-x.md", "A", "S1", 1, "second of A"),
        ChunkRecord(1, "0001-x.md", "A", "S2", 2, "third of A"),
        ChunkRecord(2, "0002-x.md", "B", "S0", 0, "only of B"),
    ]

    pool = _diverse_pool(ranked, size=10, max_per_proposal=2)

    assert [c.text for c in pool] == ["best of A", "second of A", "only of B"]


def test_naming_an_se_number_does_not_duplicate_a_chunk_already_in_the_pool(
    tmp_path: Path,
) -> None:
    record = _record(296, "async await asynchronous functions concurrency")
    vectors = {
        "async await asynchronous functions concurrency": [1.0, 0.0],
        "SE-0296": [1.0, 0.0],
    }
    hybrid = _hybrid(tmp_path, vectors, {"async await asynchronous functions concurrency": 1.0})
    hybrid.build([record])

    results = hybrid.search("SE-0296", k=5)

    assert len(results) == 1


def test_build_with_precomputed_vectors_never_embeds_the_corpus() -> None:
    records = [_record(1, "alpha release notes"), _record(2, "beta release notes")]
    dense = DenseRetriever(
        FakeEmbedder({"alpha": [1.0, 0.0]}, dimension=2, passages=False),
        QdrantClient(location=":memory:"),
    )
    reranker = FakeReranker({"alpha release notes": 1.0, "beta release notes": 0.5})
    hybrid = HybridRetriever(dense, BM25Index(), reranker)

    hybrid.build(records, vectors=[[1.0, 0.0], [0.0, 1.0]])

    assert [(r.chunk.se_number, r.score) for r in hybrid.search("alpha", k=2)] == [
        (1, 1.0),
        (2, 0.5),
    ]


def _chunk(se_number: int, index: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section=f"Section {index}",
        chunk_index=index,
        text=text,
    )


class _SpyReranker(FakeReranker):
    def __init__(self, scores: dict[str, float]) -> None:
        super().__init__(scores)
        self.pools: list[list[ChunkRecord]] = []

    def rerank(self, query: str, candidates: list[ChunkRecord]) -> list[tuple[ChunkRecord, float]]:
        self.pools.append(list(candidates))
        return super().rerank(query, candidates)


def _within(
    tmp_path: Path,
    records: list[ChunkRecord],
    scores: dict[str, float],
    vectors: dict[str, list[float]] | None = None,
):
    """A retriever with search()'s default pool of 60, so that a test of the
    per-proposal cap of 10 cannot pass on the pool size instead."""
    reranker = _SpyReranker(scores)
    embedder = FakeEmbedder(vectors or {}, dimension=2)
    dense = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "q")))
    hybrid = HybridRetriever(dense, BM25Index(), reranker)
    hybrid.build(records)
    return hybrid, reranker


def test_search_within_answers_from_the_named_proposal_only(tmp_path: Path) -> None:
    """Another proposal's chunk that matches the question better is not a
    passage of the proposal the lookup asked for."""
    records = [
        _chunk(2, 0, "typed throws everywhere, typed throws"),
        _chunk(413, 0, "motivation"),
        _chunk(413, 1, "typed throws in detail"),
    ]
    hybrid, reranker = _within(tmp_path, records, {"typed throws in detail": 0.9})

    results = hybrid.search_within("typed throws", 413)

    assert [r.chunk for r in results] == [records[2]]
    assert all(c.se_number == 413 for c in reranker.pools[0])


def test_search_within_returns_the_best_k_best_first(tmp_path: Path) -> None:
    records = [_chunk(413, i, f"typed throws part {i}") for i in range(4)]
    scores = {"typed throws part 1": 0.2, "typed throws part 3": 0.9, "typed throws part 0": 0.5}
    hybrid, _ = _within(tmp_path, records, scores)

    results = hybrid.search_within("typed throws", 413, k=2)

    assert [r.chunk.chunk_index for r in results] == [3, 0]
    assert [r.score for r in results] == [0.9, 0.5]


def test_the_reranker_scores_at_most_ten_chunks_whatever_the_proposals_length(
    tmp_path: Path,
) -> None:
    """SE-0344 has 126 chunks; the reranker is the step that costs."""
    records = [_chunk(344, i, f"distributed actor runtime part {i}") for i in range(126)]
    hybrid, reranker = _within(tmp_path, records, {})

    hybrid.search_within("distributed actor runtime", 344)

    assert len(reranker.pools) == 1
    assert len(reranker.pools[0]) == 10


def test_an_unknown_number_or_one_with_no_chunks_finds_nothing(tmp_path: Path) -> None:
    hybrid, reranker = _within(tmp_path, [_chunk(1, 0, "keywords as labels")], {})

    assert hybrid.search_within("keywords", 999) == []
    assert hybrid.search_within("keywords", 519) == []
    assert reranker.pools == []


def test_search_within_before_build_or_with_k_below_one_is_refused(tmp_path: Path) -> None:
    hybrid = _hybrid(tmp_path, {}, {})
    with pytest.raises(RuntimeError):
        hybrid.search_within("q", 1)

    hybrid.build([_chunk(1, 0, "keywords")])
    with pytest.raises(ValueError, match="at least 1"):
        hybrid.search_within("q", 1, k=0)


def test_a_proposals_ids_are_the_positions_both_indexes_use(tmp_path: Path) -> None:
    """The ids search_within passes are positions in the list build() was
    given, which is what DenseRetriever and BM25Index number their records by;
    chunks of one proposal need not be adjacent."""
    records = [
        _chunk(1, 0, "alpha"),
        _chunk(2, 0, "beta"),
        _chunk(1, 1, "gamma"),
        _chunk(3, 0, "delta"),
        _chunk(1, 2, "epsilon"),
    ]
    hybrid, reranker = _within(tmp_path, records, {})

    hybrid.search_within("alpha gamma epsilon", 1, k=3)

    assert sorted(c.text for c in reranker.pools[0]) == ["alpha", "epsilon", "gamma"]


def _long_proposal() -> list[ChunkRecord]:
    """15 chunks of SE-0413, so the cap of 10 leaves 5 out."""
    return [_chunk(413, i, f"filler text number {i}") for i in range(15)]


def test_a_chunk_only_bm25_finds_past_the_tenth_still_reaches_the_reranker(
    tmp_path: Path,
) -> None:
    """The embeddings put the passage last of the 15, so it is in the top 10
    only if BM25's ranking counts."""
    records = _long_proposal()
    records[13] = _chunk(413, 13, "typed throws in a generic context")
    vectors = {_indexed(r): [1.0, 0.0] for r in records}
    vectors[_indexed(records[13])] = [0.0, 1.0]
    vectors["typed throws"] = [1.0, 0.0]
    hybrid, reranker = _within(
        tmp_path, records, {"typed throws in a generic context": 1.0}, vectors
    )

    results = hybrid.search_within("typed throws", 413)

    assert records[13] in reranker.pools[0]
    assert [r.chunk for r in results] == [records[13]]


def test_a_chunk_only_dense_search_finds_past_the_tenth_still_reaches_the_reranker(
    tmp_path: Path,
) -> None:
    """The query shares no word with any chunk, so BM25 ranks nothing and
    only the embeddings can find the passage."""
    records = _long_proposal()
    vectors = {_indexed(r): [0.0, 1.0] for r in records}
    vectors[_indexed(records[12])] = [1.0, 0.0]
    vectors["zzz"] = [1.0, 0.0]
    hybrid, reranker = _within(tmp_path, records, {"filler text number 12": 1.0}, vectors)

    results = hybrid.search_within("zzz", 413)

    assert records[12] in reranker.pools[0]
    assert [r.chunk for r in results] == [records[12]]
