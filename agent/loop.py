"""RAG orchestration: retrieve relevant chunks, build a grounded prompt, generate
an answer. Never raises on an empty retrieval result - an empty excerpt list
just becomes a prompt with no excerpts, and the system prompt's own rule
("say I don't know" when the excerpts don't support an answer) covers it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from agent.backends.base import LLMBackend
from agent.prompts import build_messages
from retrieval.dense import ChunkRecord


class _SearchResult(Protocol):
    chunk: ChunkRecord


class Retriever(Protocol):
    def search(self, query: str, k: int) -> Sequence[_SearchResult]: ...


@dataclass(frozen=True)
class AgentAnswer:
    question: str
    answer: str
    chunks: list[ChunkRecord]


def answer_question(
    question: str, retriever: Retriever, backend: LLMBackend, k: int = 5
) -> AgentAnswer:
    results = retriever.search(question, k=k)
    chunks = [result.chunk for result in results]
    messages = build_messages(question, chunks)
    response = backend.generate(messages)
    return AgentAnswer(question=question, answer=response.content, chunks=chunks)
