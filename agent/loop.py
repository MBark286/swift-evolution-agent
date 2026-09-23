"""RAG orchestration: retrieve relevant chunks, build a grounded prompt, generate
an answer. Never raises on an empty retrieval result - an empty excerpt list
just becomes a prompt with no excerpts, and the system prompt's own rule
("say I don't know" when the excerpts don't support an answer) covers it.
Raises whatever the retriever raises, and BackendError from the backend.

Each retrieved chunk keeps the score the retriever gave it. The prompt does
not use it, but anything that shows or measures an answer has to see how sure
retrieval was of each chunk, and a score dropped here cannot be recovered
further down.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from agent.backends.base import LLMBackend
from agent.prompts import build_messages
from retrieval.dense import ChunkRecord


class SearchHit(Protocol):
    """What a retriever returns per chunk: the chunk, and the score it ranked by."""

    @property
    def chunk(self) -> ChunkRecord: ...

    @property
    def score(self) -> float: ...


class Retriever(Protocol):
    def search(self, query: str, k: int) -> Sequence[SearchHit]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk the model was shown, with the score that ranked it.

    The score is whatever the retriever ranks by: the cross-encoder's raw
    logit for HybridRetriever, not a probability and not comparable across
    retrievers."""

    chunk: ChunkRecord
    score: float


@dataclass(frozen=True)
class AgentAnswer:
    question: str
    answer: str
    retrieved: list[RetrievedChunk]

    @property
    def chunks(self) -> list[ChunkRecord]:
        return [r.chunk for r in self.retrieved]


def answer_question(
    question: str, retriever: Retriever, backend: LLMBackend, k: int = 5
) -> AgentAnswer:
    retrieved = [RetrievedChunk(r.chunk, r.score) for r in retriever.search(question, k=k)]
    messages = build_messages(question, [r.chunk for r in retrieved])
    response = backend.generate(messages)
    return AgentAnswer(question=question, answer=response.content, retrieved=retrieved)
