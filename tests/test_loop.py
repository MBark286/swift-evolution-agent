"""RAG orchestration wiring: FakeBackend + a fake retriever, no model or network."""

from __future__ import annotations

from dataclasses import dataclass

from agent.backends.fake import FakeBackend
from agent.loop import answer_question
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


@dataclass(frozen=True)
class _FakeSearchResult:
    chunk: ChunkRecord


class _FakeRetriever:
    def __init__(self, chunks: list[ChunkRecord]) -> None:
        self._chunks = chunks
        self.last_query: str | None = None
        self.last_k: int | None = None

    def search(self, query: str, k: int) -> list[_FakeSearchResult]:
        self.last_query = query
        self.last_k = k
        return [_FakeSearchResult(chunk=c) for c in self._chunks[:k]]


def test_answer_question_returns_the_backend_response() -> None:
    retriever = _FakeRetriever([_record(1, "about A")])
    backend = FakeBackend(["the answer"])

    result = answer_question("what is A?", retriever, backend, k=5)

    assert result.answer == "the answer"
    assert result.question == "what is A?"
    assert result.chunks == [_record(1, "about A")]


def test_answer_question_passes_k_through_to_the_retriever() -> None:
    retriever = _FakeRetriever([_record(i, f"text {i}") for i in range(10)])
    backend = FakeBackend(["ok"])

    answer_question("q", retriever, backend, k=3)

    assert retriever.last_k == 3


def test_answer_question_with_no_retrieved_chunks_still_calls_the_backend() -> None:
    retriever = _FakeRetriever([])
    backend = FakeBackend(["I don't know"])

    result = answer_question("an unanswerable question", retriever, backend, k=5)

    assert result.answer == "I don't know"
    assert result.chunks == []
