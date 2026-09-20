"""Cross-encoder reranking: score each (query, candidate) pair jointly with one
model, instead of by precomputed vector proximity. This is what fixes the
"hubness" false positives raw cosine similarity produces - a cross-encoder
reads the query and the candidate together, so it cannot be fooled by a
candidate that merely sits in a generic, crowded region of the embedding
space.
"""

from __future__ import annotations

from typing import Protocol

from .dense import ChunkRecord, context_header


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ChunkRecord]) -> list[tuple[ChunkRecord, float]]:
        """candidates, paired with a relevance score, sorted best first."""
        ...


class CrossEncoderReranker:
    """Any fastembed TextCrossEncoder model; defaults to Xenova/ms-marco-MiniLM-L-6-v2.
    Downloads the model on first use; construction raises whatever
    fastembed/huggingface_hub raises if that download or load fails (no
    network, model removed upstream, etc.) - uncaught, since there is nothing
    this class can usefully do instead of a working model."""

    MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name or self.MODEL_NAME)

    def rerank(self, query: str, candidates: list[ChunkRecord]) -> list[tuple[ChunkRecord, float]]:
        if not candidates:
            return []
        # A chunk's own text almost never names its own proposal (see
        # context_header's docstring) - score the header alongside it, or
        # the model has no way to tell a proposal's own content apart from
        # another proposal's passing mention of it.
        texts = [f"{context_header(c)}\n{c.text}" for c in candidates]
        scores = list(self._model.rerank(query, texts))
        paired = list(zip(candidates, (float(s) for s in scores), strict=True))
        paired.sort(key=lambda pair: pair[1], reverse=True)
        return paired


class FakeReranker:
    """Deterministic reranker for tests: looks up hand-assigned scores, no model."""

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def rerank(self, query: str, candidates: list[ChunkRecord]) -> list[tuple[ChunkRecord, float]]:
        paired = [(c, self._scores.get(c.text, 0.0)) for c in candidates]
        paired.sort(key=lambda pair: pair[1], reverse=True)
        return paired
