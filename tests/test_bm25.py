"""BM25 lexical search: no model, no network, exercised for real."""

from __future__ import annotations

import pytest

from retrieval.bm25 import BM25Index
from retrieval.dense import ChunkRecord


def _record(se_number: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section="Introduction",
        chunk_index=0,
        text=text,
    )


def test_indexes_context_header_so_a_proposal_matches_its_own_number() -> None:
    # A proposal's own body almost never mentions its own SE number (see
    # context_header's docstring) - "0296" here never appears in any
    # record's text, only in the header build() now indexes alongside it.
    index = BM25Index()
    index.build(
        [
            ChunkRecord(296, "0296-x.md", "Async/await", "Introduction", 0, "asynchronous code"),
            ChunkRecord(1, "0001-x.md", "Keywords", "Introduction", 0, "argument labels"),
            ChunkRecord(413, "0413-x.md", "Typed throws", "Introduction", 0, "error handling"),
        ]
    )

    results = index.search("SE-0296", k=5)

    assert results[0].chunk.se_number == 296


def test_exact_term_match_ranks_first() -> None:
    index = BM25Index()
    index.build(
        [
            _record(1, "async await structured concurrency actors"),
            _record(2, "property wrappers and actor isolation inference"),
            _record(3, "typed throws for error handling"),
        ]
    )

    results = index.search("actor isolation", k=3)

    assert results[0].chunk.se_number == 2


def test_search_before_build_raises() -> None:
    index = BM25Index()

    with pytest.raises(RuntimeError):
        index.search("anything", k=5)


def test_build_on_empty_records_does_not_crash() -> None:
    index = BM25Index()

    index.build([])

    assert index.search("anything", k=5) == []


def test_no_term_overlap_returns_no_results() -> None:
    index = BM25Index()
    index.build([_record(1, "async await structured concurrency")])

    results = index.search("zzz nonexistent qqq", k=5)

    assert results == []


def test_search_respects_k_limit() -> None:
    index = BM25Index()
    index.build([_record(i, f"actor executor {i} custom scheduling") for i in range(10)])

    results = index.search("actor executor custom", k=3)

    assert len(results) == 3


def test_build_on_all_punctuation_corpus_does_not_crash() -> None:
    # Every record tokenizes to nothing: rank_bm25's own idf computation would
    # divide by zero if given a corpus with no terms at all.
    index = BM25Index()

    index.build([_record(1, "!!!"), _record(2, "???"), _record(3, "..~~")])

    assert index.search("anything", k=5) == []


def test_exact_term_match_survives_when_its_idf_is_exactly_zero() -> None:
    # "actor" appears in exactly 2 of 4 chunks, making its idf exactly 0
    # (log(4-2+0.5) - log(2+0.5) == 0) - a real match, not a non-match.
    index = BM25Index()
    index.build(
        [
            _record(1, "actor isolation basics"),
            _record(2, "actor executors deep dive"),
            _record(3, "typed throws for error handling"),
            _record(4, "if and switch expressions"),
        ]
    )

    results = index.search("actor", k=5)

    assert {r.chunk.se_number for r in results} == {1, 2}


def test_failed_rebuild_leaves_the_previous_index_searchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = BM25Index()
    index.build([_record(1, "hello world"), _record(2, "foo bar")])

    def _raise(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated rank_bm25 failure")

    monkeypatch.setattr("retrieval.bm25.BM25Okapi", _raise)
    with pytest.raises(RuntimeError, match="simulated rank_bm25 failure"):
        index.build([_record(3, "unrelated"), _record(4, "content")])

    results = index.search("hello", k=5)
    assert [r.chunk.se_number for r in results] == [1]
