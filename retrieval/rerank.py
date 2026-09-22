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
    # fastembed pads every pair in a batch to that batch's longest sequence, so
    # one long chunk inflates the cost of everything batched with it. Chunks run
    # to 1500 characters and a reranked pool mixes long and short ones, which is
    # the worst case for padding. Measured on the 60 longest chunks in the real
    # corpus, one rerank, peak RSS of the process and wall time:
    #
    #     batch  peak RSS   the rerank adds   time
    #        64    1699 MiB        1345 MiB   10.42s   (fastembed's default)
    #        32    1235 MiB         881 MiB    7.76s
    #        16    1236 MiB         867 MiB    7.74s
    #         8     785 MiB         449 MiB    7.81s
    #         4     575 MiB         219 MiB    7.17s
    #         2     430 MiB          90 MiB    6.66s
    #         1     362 MiB          30 MiB    5.95s
    #
    # 1 is both the smallest and the fastest: batching saves less than padding
    # wastes, at every size. It is a cost change and not a behaviour change,
    # checked rather than assumed: over the 147 questions of the forum, dev and
    # held-out splits, every one of them returns the same five chunks in the
    # same order at batch size 1 as at 64, so recall@k and MRR are unchanged to
    # the last decimal on all three. retrieval.embeddings reached the same
    # conclusion about batching for the same reason.
    BATCH_SIZE = 1

    def __init__(self, model_name: str | None = None, batch_size: int | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name or self.MODEL_NAME)
        self._batch_size = batch_size if batch_size is not None else self.BATCH_SIZE

    def rerank(self, query: str, candidates: list[ChunkRecord]) -> list[tuple[ChunkRecord, float]]:
        if not candidates:
            return []
        # A chunk's own text almost never names its own proposal (see
        # context_header's docstring) - score the header alongside it, or
        # the model has no way to tell a proposal's own content apart from
        # another proposal's passing mention of it.
        texts = [f"{context_header(c)}\n{c.text}" for c in candidates]
        scores = list(self._model.rerank(query, texts, batch_size=self._batch_size))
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
