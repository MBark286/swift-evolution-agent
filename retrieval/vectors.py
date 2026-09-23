"""The corpus embeddings, computed once by ingest and loaded from disk after.

Embedding the 11493 chunks takes about ten minutes, so nothing that answers a
question may do it. save_vectors() writes the vectors to one uncompressed
.npz file together with what they were computed from, load_vectors() reads
them back and refuses a file that does not belong to the chunks it is loaded
with, and check_against() refuses one the embedder in use would not have
produced.

Those refusals are the point of the module. Vectors computed from another
chunk file, from the same chunks in another order, or by another model all
load without error and search the wrong text: every query still returns five
confident results, and nothing downstream can tell.

So the file records a digest of the exact texts that were embedded
(retrieval.dense.embedding_text, in chunk order) and the embedding model's
name, and loading checks both. The digest covers the embedded text rather
than the chunk file's bytes on purpose: a change to context_header changes
what every chunk is embedded as without changing one byte of the chunk file,
and must still invalidate the vectors. The name does not pin the weights,
though. fastembed resolves a model name to whatever revision of the ONNX
export it downloads, so check_against() re-embeds a few of the texts with the
live embedder and compares, which catches changed weights, tokenisation or
pooling behind an unchanged name.

Raises VectorFileError on a missing, unreadable or damaged file, a missing
field, a wrong shape or dtype, a non-finite value, or any mismatch, with a
message that says which.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

from .embeddings import Embedder

_FIELDS = ("vectors", "texts_sha256", "model")
_UNREADABLE = (OSError, ValueError, EOFError, NotImplementedError, zipfile.BadZipFile, zlib.error)
# Re-embedding the same text with the same model reproduces its vector to
# float32 rounding; a different model, or the same name over different
# weights, lands nowhere near this.
_SAME_VECTOR_COSINE = 0.9999


class VectorFileError(Exception):
    """The vector file is missing, malformed, or was computed from something else."""


def default_path(chunks_path: Path) -> Path:
    """Where the vectors for a chunk file live unless told otherwise:
    chunks.jsonl -> chunks.vectors.npz, next to it."""
    return chunks_path.with_suffix(".vectors.npz")


def texts_digest(texts: Iterable[str]) -> str:
    """SHA-256 over the texts in order, each prefixed with its length, so that
    no two different lists of texts can concatenate to the same bytes."""
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def save_vectors(
    path: Path, vectors: NDArray[np.float32], texts: Sequence[str], model_name: str
) -> None:
    """Write `vectors`, the embeddings of `texts` in the same order, to `path`.

    Written to a temporary file and renamed into place, so an interrupted
    write never leaves a truncated file where a good one is expected, and a
    failed one leaves no temporary file behind."""
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise VectorFileError(f"{vectors.shape} vectors for {len(texts)} texts")
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            np.savez(
                f,
                vectors=vectors.astype(np.float32, copy=False),
                texts_sha256=np.array(texts_digest(texts)),
                model=np.array(model_name),
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_vectors(
    path: Path, texts: Sequence[str], model_name: str, dimension: int
) -> NDArray[np.float32]:
    """The vectors saved at `path`, provided they are the embeddings of exactly
    `texts`, in that order, by `model_name`, at `dimension`."""
    if not path.exists():
        raise VectorFileError(f"{path} does not exist")
    # numpy reads only the bytes an array needs, so a zip member's checksum is
    # never checked on load and a damaged vector would load as a wrong one.
    # testzip() reads every member through and checks each against its CRC.
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                damaged = archive.testzip()
            if damaged is not None:
                raise VectorFileError(f"{path} is damaged: {damaged} fails its checksum")
    except _UNREADABLE as e:
        raise VectorFileError(f"{path} is not a readable vector file: {e}") from e
    try:
        loaded = np.load(path, allow_pickle=False)
    except _UNREADABLE as e:
        raise VectorFileError(f"{path} is not a readable vector file: {e}") from e
    if not isinstance(loaded, NpzFile):
        raise VectorFileError(f"{path} is a single array, not a vector file")
    with loaded as data:
        missing = [name for name in _FIELDS if name not in data.files]
        if missing:
            raise VectorFileError(f"{path} has no {', '.join(missing)}")
        try:
            members = {name: data[name] for name in _FIELDS}
        except _UNREADABLE as e:
            raise VectorFileError(f"{path} is not a readable vector file: {e}") from e
    # NpzFile hands back a member's raw bytes when it is not an .npy array.
    for name, member in members.items():
        if not isinstance(member, np.ndarray):
            raise VectorFileError(f"{path} is not a readable vector file: {name} is not an array")
    vectors = members["vectors"]
    saved_digest = str(members["texts_sha256"])
    saved_model = str(members["model"])

    if saved_model != model_name:
        raise VectorFileError(f"{path} was computed by {saved_model}, not {model_name}")
    if vectors.ndim != 2 or vectors.shape != (len(texts), dimension):
        raise VectorFileError(
            f"{path} holds vectors of shape {vectors.shape}, expected ({len(texts)}, {dimension})"
        )
    if vectors.dtype != np.float32:
        raise VectorFileError(f"{path} holds {vectors.dtype} vectors, expected float32")
    if not np.isfinite(vectors).all():
        raise VectorFileError(f"{path} holds vectors with non-finite values")
    if saved_digest != texts_digest(texts):
        raise VectorFileError(
            f"{path} was computed from different chunk texts than the ones being loaded"
        )
    return vectors


def check_against(
    embedder: Embedder, texts: Sequence[str], vectors: NDArray[np.float32], sample: int = 3
) -> None:
    """Re-embed `sample` of the texts, spread from first to last, and raise
    VectorFileError unless `embedder` reproduces their saved vectors.

    The passages are embedded as passages, through embed(), never
    embed_query(): that is how they were embedded when the file was written."""
    if not texts:
        return
    picks = sorted({round(i * (len(texts) - 1) / max(sample - 1, 1)) for i in range(sample)})
    saved = vectors[picks]
    try:
        live = np.asarray(embedder.embed([texts[i] for i in picks]), dtype=np.float32)
    except ValueError as e:
        raise VectorFileError(f"the embedding model in use returned malformed vectors: {e}") from e
    if live.shape != saved.shape:
        raise VectorFileError(
            f"the embedding model in use returns vectors of shape {live.shape[1:]}, "
            f"the saved ones are {saved.shape[1:]}"
        )
    if not np.isfinite(live).all():
        raise VectorFileError("the embedding model in use returned non-finite vectors")
    norms = np.linalg.norm(live, axis=1) * np.linalg.norm(saved, axis=1)
    cosines = (live * saved).sum(axis=1) / np.where(norms == 0, 1.0, norms)
    worst = int(cosines.argmin())
    if not cosines[worst] >= _SAME_VECTOR_COSINE:
        raise VectorFileError(
            f"the embedding model in use does not reproduce the saved vectors "
            f"(cosine {cosines[worst]:.4f} on chunk {picks[worst]}), so they were computed "
            f"by different weights behind the same model name"
        )
