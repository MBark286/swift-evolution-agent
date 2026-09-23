"""Turn text into fixed-length vectors for similarity search.

FastEmbedEmbedder wraps BAAI/bge-small-en-v1.5 via fastembed (ONNX runtime,
no torch): the model downloads once from Hugging Face on first use and
caches locally. Tests use FakeEmbedder instead, with hand-assigned vectors,
so retrieval logic is exercised without a network call or a model load.
"""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    @property
    def dimension(self) -> int:
        """Length of every vector this embedder produces."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per input text, in the same order. For passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """One vector for a search query. Separate from embed() because
        bge-v1.5 is an asymmetric retriever: queries take an instruction
        prefix, passages take none."""
        ...


class FastEmbedEmbedder:
    """BAAI/bge-small-en-v1.5 via fastembed. Downloads the model on first use.

    batch_size defaults to 1, not fastembed's own default of 256: chunk
    lengths vary widely (a few hundred chars typically, but a fenced code
    block can push one past 2000), and fastembed pads every item in a
    batch to that batch's longest sequence. A single long outlier in a
    256-item batch inflates the whole batch's cost - measured on the real
    corpus, batch_size=1 embeds it in ~12 minutes; batch_size=256 (the
    fastembed default) takes on the order of hours for the same corpus.
    """

    MODEL_NAME = "BAAI/bge-small-en-v1.5"
    DIMENSION = 384
    # bge-v1.5's own documented usage for short-query/long-passage retrieval:
    # the instruction goes on the query, never on the passage. Measured on the
    # dev split it was the best configuration tried (recall@5 0.903 vs 0.879)
    # but the paired bootstrap interval spans zero - adopted on the model
    # documentation, not on that number, which does not establish it.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, batch_size: int = 1) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=self.MODEL_NAME)
        self._batch_size = batch_size

    @property
    def dimension(self) -> int:
        return self.DIMENSION

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([self.QUERY_PREFIX + text])[0]


class FakeEmbedder:
    """Deterministic embedder for tests: looks up hand-assigned vectors, no model.

    `passages=False` makes embed() fail the test while embed_query() keeps
    working, for tests that a caller given precomputed vectors never embeds
    the corpus itself."""

    def __init__(
        self, vectors: dict[str, list[float]], dimension: int, passages: bool = True
    ) -> None:
        self._vectors = vectors
        self._dimension = dimension
        self._passages = passages

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._passages:
            raise AssertionError("the corpus was embedded although its vectors were given")
        return [self._lookup(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """No prefix: the tests' vectors are keyed by the literal query."""
        return self._lookup(text)

    def _lookup(self, text: str) -> list[float]:
        return self._vectors.get(text, [0.0] * self._dimension)
