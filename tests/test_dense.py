"""Dense retrieval wiring: FakeEmbedder gives full control over vector geometry,
so search-order assertions are deterministic without a model or the network.
Qdrant itself runs for real, in local-path mode against a tmp_path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from retrieval.dense import (
    ChunkRecord,
    DenseRetriever,
    context_header,
    embedding_text,
    load_chunk_records,
)
from retrieval.embeddings import FakeEmbedder

FIXTURES = Path(__file__).parent / "fixtures"


def _record(se_number: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section="Introduction",
        chunk_index=0,
        text=text,
    )


def _indexed(record: ChunkRecord) -> str:
    """The exact string DenseRetriever.build() embeds for a record - see its
    docstring for why the header is included."""
    return f"{context_header(record)}\n{record.text}"


def test_dense_search_embeds_the_query_through_embed_query(tmp_path: Path) -> None:
    """The query path must go through embed_query, not embed: bge-v1.5 is an
    asymmetric retriever and the instruction prefix belongs on the query
    only. A FakeEmbedder that answers embed() but not embed_query() would
    silently return zero vectors if search() used the wrong one."""
    seen: list[str] = []

    class _RecordingEmbedder(FakeEmbedder):
        def embed_query(self, text: str) -> list[float]:
            seen.append(text)
            return super().embed_query(text)

    record = _record(1, "about A")
    embedder = _RecordingEmbedder({_indexed(record): [1.0, 0.0], "q": [1.0, 0.0]}, dimension=2)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))
    retriever.build([record])

    retriever.search("q", k=1)

    assert seen == ["q"]


def test_load_chunk_records_from_jsonl() -> None:
    records = load_chunk_records(FIXTURES / "chunks_sample.jsonl")
    assert [r.se_number for r in records] == [1, 2]
    assert records[0].text == "chunk about topic A"
    assert records[0].status == "implemented"
    assert records[0].swift_version == "2.2"


def test_search_returns_nearest_record_first(tmp_path: Path) -> None:
    records = [_record(1, "about A"), _record(2, "about B"), _record(3, "about C")]
    vectors = {
        _indexed(records[0]): [1.0, 0.0, 0.0],
        _indexed(records[1]): [0.0, 1.0, 0.0],
        _indexed(records[2]): [0.0, 0.0, 1.0],
        "close to A": [0.9, 0.1, 0.0],
    }
    embedder = FakeEmbedder(vectors, dimension=3)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))

    retriever.build(records)
    results = retriever.search("close to A", k=2)

    assert [r.chunk.se_number for r in results] == [1, 2]
    assert results[0].score > results[1].score


def test_search_respects_k_limit(tmp_path: Path) -> None:
    records = [_record(i, f"text {i}") for i in range(5)]
    vectors = {_indexed(r): [float(i), 0.0] for i, r in enumerate(records)}
    vectors["query"] = [2.0, 0.0]
    embedder = FakeEmbedder(vectors, dimension=2)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))

    retriever.build(records)
    results = retriever.search("query", k=2)

    assert len(results) == 2


def test_build_on_empty_records_does_not_crash(tmp_path: Path) -> None:
    embedder = FakeEmbedder({}, dimension=3)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))

    retriever.build([])

    assert retriever.search("anything", k=5) == []


def test_rebuild_replaces_the_previous_index(tmp_path: Path) -> None:
    first, second = _record(1, "first"), _record(2, "second")
    vectors = {_indexed(first): [1.0, 0.0], _indexed(second): [0.0, 1.0], "query": [1.0, 0.0]}
    embedder = FakeEmbedder(vectors, dimension=2)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))

    retriever.build([first])
    retriever.build([second])
    results = retriever.search("query", k=5)

    assert [r.chunk.se_number for r in results] == [2]


def test_search_before_build_raises() -> None:
    retriever = DenseRetriever(FakeEmbedder({}, dimension=2), QdrantClient(location=":memory:"))

    with pytest.raises(RuntimeError):
        retriever.search("anything", k=5)


class _RaisingEmbedder:
    """Embeds normally except for one call - simulates a transient failure mid-rebuild."""

    def __init__(self, good: FakeEmbedder, fail_on_call: int) -> None:
        self._good = good
        self._fail_on_call = fail_on_call
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._good.dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == self._fail_on_call:
            raise RuntimeError("simulated transient embedding failure")
        return self._good.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._good.embed_query(text)


def test_failed_rebuild_leaves_the_previous_index_searchable(tmp_path: Path) -> None:
    first, second = _record(1, "first"), _record(2, "second")
    vectors = {_indexed(first): [1.0, 0.0], _indexed(second): [0.0, 1.0], "query": [1.0, 0.0]}
    # call 1 = first build (succeeds), call 2 = second build (fails), call 3 = search (succeeds).
    embedder = _RaisingEmbedder(FakeEmbedder(vectors, dimension=2), fail_on_call=2)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))

    retriever.build([first])
    with pytest.raises(RuntimeError):
        retriever.build([second])

    results = retriever.search("first", k=5)
    assert [r.chunk.se_number for r in results] == [1]


def test_fastembed_query_prefix_is_applied_to_queries_only() -> None:
    """bge-v1.5's documented asymmetric usage: instruction on the query,
    nothing on the passage. Checked without loading the model."""
    from retrieval.embeddings import FastEmbedEmbedder

    calls: list[list[str]] = []

    class _NoModel(FastEmbedEmbedder):
        def __init__(self) -> None:  # skip the model download
            pass

        def embed(self, texts: list[str]) -> list[list[float]]:
            calls.append(texts)
            return [[0.0]] * len(texts)

    _NoModel().embed_query("what is typed throws")

    assert calls == [
        ["Represent this sentence for searching relevant passages: what is typed throws"]
    ]


def test_embedding_text_is_what_build_embeds() -> None:
    record = _record(296, "Async/await lets you write asynchronous code.")

    assert embedding_text(record) == _indexed(record)


def test_build_with_precomputed_vectors_searches_them_without_embedding(tmp_path: Path) -> None:
    records = [_record(1, "about A"), _record(2, "about B")]
    embedder = FakeEmbedder({"close to B": [0.1, 0.9]}, dimension=2, passages=False)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))

    retriever.build(records, vectors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    results = retriever.search("close to B", k=2)

    assert [r.chunk.se_number for r in results] == [2, 1]


def test_precomputed_vectors_rank_exactly_as_embedding_at_build_does(tmp_path: Path) -> None:
    records = [_record(i, f"text {i}") for i in range(4)]
    geometry = {_indexed(r): [float(i), 1.0, 0.5] for i, r in enumerate(records)}
    geometry["query"] = [2.0, 1.0, 0.0]
    embedder = FakeEmbedder(geometry, dimension=3)
    embedded = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "a")))
    loaded = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "b")))

    embedded.build(records)
    loaded.build(records, vectors=np.array(embedder.embed([_indexed(r) for r in records])))

    def ranked(retriever: DenseRetriever) -> list[tuple[int | None, float]]:
        return [(r.chunk.se_number, round(r.score, 6)) for r in retriever.search("query", k=4)]

    assert ranked(loaded) == ranked(embedded)


def test_build_refuses_a_vector_count_that_does_not_match_and_keeps_the_old_index(
    tmp_path: Path,
) -> None:
    first = _record(1, "first")
    embedder = FakeEmbedder({_indexed(first): [1.0, 0.0], "query": [1.0, 0.0]}, dimension=2)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))
    retriever.build([first])

    with pytest.raises(ValueError, match="1 vectors for 2 records"):
        retriever.build([first, _record(2, "second")], vectors=[[1.0, 0.0]])

    assert [r.chunk.se_number for r in retriever.search("query", k=5)] == [1]


def test_build_refuses_vectors_of_the_wrong_dimension(tmp_path: Path) -> None:
    retriever = DenseRetriever(FakeEmbedder({}, dimension=2), QdrantClient(location=":memory:"))

    with pytest.raises(ValueError, match="3 dimensions, expected 2"):
        retriever.build([_record(1, "a")], vectors=[[1.0, 0.0, 0.0]])


def test_search_among_ranks_only_the_given_records(tmp_path: Path) -> None:
    records = [_record(1, "a"), _record(2, "b"), _record(3, "c")]
    vectors = {
        _indexed(records[0]): [1.0, 0.0],
        _indexed(records[1]): [0.9, 0.1],
        _indexed(records[2]): [0.0, 1.0],
        "q": [1.0, 0.0],
    }
    retriever = DenseRetriever(
        FakeEmbedder(vectors, dimension=2), QdrantClient(path=str(tmp_path / "qdrant"))
    )
    retriever.build(records)

    among = retriever.search_among("q", [1, 2], k=5)

    assert [r.chunk for r in among] == [records[1], records[2]]


def test_a_records_point_id_is_its_position_in_the_build(tmp_path: Path) -> None:
    """search_among's ids, and HybridRetriever's per-proposal ids, are
    positions in the list build() was given."""
    records = [_record(n, f"text {n}") for n in range(5)]
    retriever = DenseRetriever(
        FakeEmbedder({}, dimension=2), QdrantClient(path=str(tmp_path / "qdrant"))
    )
    retriever.build(records)

    for i, record in enumerate(records):
        assert [r.chunk for r in retriever.search_among("q", [i], k=1)] == [record]


def test_search_among_nothing_or_an_id_outside_the_index(tmp_path: Path) -> None:
    retriever = DenseRetriever(
        FakeEmbedder({}, dimension=2), QdrantClient(path=str(tmp_path / "qdrant"))
    )
    with pytest.raises(RuntimeError):
        retriever.search_among("q", [0], k=1)
    retriever.build([_record(1, "a")])

    assert retriever.search_among("q", [], k=1) == []
    with pytest.raises(IndexError):
        retriever.search_among("q", [1], k=1)
