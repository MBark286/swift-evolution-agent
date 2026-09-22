"""Reranking: FakeReranker's ordering, and how CrossEncoderReranker calls its model.

The cross-encoder tests use a recording stand-in rather than the real model:
loading it costs 61 MiB and a download, and what is under test is the call,
not the model's opinion."""

from __future__ import annotations

from retrieval.dense import ChunkRecord, context_header
from retrieval.rerank import CrossEncoderReranker, FakeReranker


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


class _RecordingModel:
    """Stands in for fastembed's TextCrossEncoder and remembers how it was called."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def rerank(self, query: str, documents: list[str], **kwargs: object) -> list[float]:
        self.calls.append({"query": query, "documents": list(documents), **kwargs})
        return [float(len(documents) - i) for i in range(len(documents))]


def _reranker_with(model: _RecordingModel, batch_size: int | None = None) -> CrossEncoderReranker:
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker._model = model  # type: ignore[attr-defined]
    reranker._batch_size = (  # type: ignore[attr-defined]
        batch_size if batch_size is not None else CrossEncoderReranker.BATCH_SIZE
    )
    return reranker


def test_rerank_passes_its_batch_size_to_the_model() -> None:
    """The regression: with no batch_size fastembed used its default of 64 and
    padded every pair to the longest in the batch, which cost 1345 MiB and 10.4
    seconds for one rerank of 60 real chunks against 30 MiB and 6.0 seconds at
    a batch size of 1."""
    model = _RecordingModel()

    _reranker_with(model).rerank("q", [_record(1, "a"), _record(2, "b")])

    assert model.calls[0]["batch_size"] == 1


def test_batch_size_is_configurable_without_touching_the_default() -> None:
    model = _RecordingModel()

    _reranker_with(model, batch_size=8).rerank("q", [_record(1, "a")])

    assert model.calls[0]["batch_size"] == 8
    assert CrossEncoderReranker.BATCH_SIZE == 1


def test_rerank_scores_the_identity_header_alongside_the_chunk_text() -> None:
    model = _RecordingModel()
    record = _record(296, "Async functions suspend.")

    _reranker_with(model).rerank("q", [record])

    document = model.calls[0]["documents"][0]  # type: ignore[index]
    assert document.startswith(context_header(record))
    assert document.endswith("Async functions suspend.")
