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
        """One vector per input text, in the same order."""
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

    def __init__(self, batch_size: int = 1) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=self.MODEL_NAME)
        self._batch_size = batch_size

    @property
    def dimension(self) -> int:
        return self.DIMENSION

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=self._batch_size)]


class FakeEmbedder:
    """Deterministic embedder for tests: looks up hand-assigned vectors, no model."""

    def __init__(self, vectors: dict[str, list[float]], dimension: int) -> None:
        self._vectors = vectors
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        zero = [0.0] * self._dimension
        return [self._vectors.get(text, zero) for text in texts]
