"""The saved corpus vectors: what they load back as, and every way loading refuses."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from retrieval.embeddings import FakeEmbedder
from retrieval.vectors import (
    VectorFileError,
    check_against,
    default_path,
    load_vectors,
    save_vectors,
    texts_digest,
)

MODEL = "some/embedding-model"
TEXTS = ["SE-0001 | Introduction\nfirst", "SE-0002 | Motivation\nsecond", "SE-0003 | x\nthird"]


def _vectors(n: int = 3, dimension: int = 4) -> np.ndarray:
    return np.arange(n * dimension, dtype=np.float32).reshape(n, dimension) / 10


def _saved(tmp_path: Path) -> Path:
    path = tmp_path / "chunks.vectors.npz"
    save_vectors(path, _vectors(), TEXTS, MODEL)
    return path


def test_saved_vectors_load_back_unchanged(tmp_path: Path) -> None:
    loaded = load_vectors(_saved(tmp_path), TEXTS, MODEL, dimension=4)

    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, _vectors())


def test_default_path_sits_next_to_the_chunk_file() -> None:
    assert default_path(Path("data/chunks.jsonl")) == Path("data/chunks.vectors.npz")


def test_save_writes_exactly_the_path_given_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "vectors.bin"

    save_vectors(path, _vectors(), TEXTS, MODEL)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["vectors.bin"]


def test_save_refuses_a_vector_count_that_does_not_match_the_texts(tmp_path: Path) -> None:
    with pytest.raises(VectorFileError):
        save_vectors(tmp_path / "v.npz", _vectors(n=2), TEXTS, MODEL)


def test_load_refuses_vectors_computed_by_another_model(tmp_path: Path) -> None:
    with pytest.raises(VectorFileError, match="other/model"):
        load_vectors(_saved(tmp_path), TEXTS, "other/model", dimension=4)


def test_load_refuses_vectors_computed_from_other_texts(tmp_path: Path) -> None:
    changed = [TEXTS[0], TEXTS[1], "SE-0003 | x\nthird, edited"]

    with pytest.raises(VectorFileError, match="different chunk texts"):
        load_vectors(_saved(tmp_path), changed, MODEL, dimension=4)


def test_load_refuses_the_same_texts_in_another_order(tmp_path: Path) -> None:
    """Every vector would still load; each would sit next to the wrong chunk."""
    with pytest.raises(VectorFileError, match="different chunk texts"):
        load_vectors(_saved(tmp_path), list(reversed(TEXTS)), MODEL, dimension=4)


def test_load_refuses_a_different_number_of_texts(tmp_path: Path) -> None:
    with pytest.raises(VectorFileError, match="shape"):
        load_vectors(_saved(tmp_path), TEXTS[:2], MODEL, dimension=4)


def test_load_refuses_the_wrong_dimension(tmp_path: Path) -> None:
    with pytest.raises(VectorFileError, match="shape"):
        load_vectors(_saved(tmp_path), TEXTS, MODEL, dimension=384)


def test_load_refuses_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(VectorFileError, match="does not exist"):
        load_vectors(tmp_path / "absent.npz", TEXTS, MODEL, dimension=4)


@pytest.mark.parametrize("content", [b"", b"not a vector file", b"PK\x03\x04truncated zip"])
def test_load_refuses_a_file_that_is_not_a_vector_file(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "broken.npz"
    path.write_bytes(content)

    with pytest.raises(VectorFileError, match="not a readable vector file"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_a_bare_array(tmp_path: Path) -> None:
    path = tmp_path / "bare.npz"
    with path.open("wb") as f:
        np.save(f, _vectors())

    with pytest.raises(VectorFileError, match="single array"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_a_file_missing_what_the_vectors_were_computed_from(tmp_path: Path) -> None:
    path = tmp_path / "partial.npz"
    with path.open("wb") as f:
        np.savez(f, vectors=_vectors())

    with pytest.raises(VectorFileError, match="texts_sha256, model"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_texts_digest_cannot_be_fooled_by_moving_a_boundary() -> None:
    assert texts_digest(["ab", "c"]) != texts_digest(["a", "bc"])
    assert texts_digest(["abc"]) != texts_digest(["ab", "c"])


def test_a_failed_save_leaves_neither_a_file_nor_a_temporary_one(tmp_path: Path) -> None:
    target = tmp_path / "vectors.npz"
    target.mkdir()

    with pytest.raises(OSError):
        save_vectors(target, _vectors(), TEXTS, MODEL)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["vectors.npz"]


def _npz(path: Path, **arrays: object) -> Path:
    fields: dict[str, object] = {
        "vectors": _vectors(),
        "texts_sha256": np.array(texts_digest(TEXTS)),
    }
    fields["model"] = np.array(MODEL)
    fields.update(arrays)
    with path.open("wb") as f:
        np.savez(f, **fields)
    return path


def test_load_refuses_a_member_that_needs_pickle_to_read(tmp_path: Path) -> None:
    path = _npz(tmp_path / "pickled.npz", vectors=np.array([object()] * 3, dtype=object))

    with pytest.raises(VectorFileError, match="not a readable vector file"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_an_archive_whose_member_is_corrupted(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    data = bytearray(path.read_bytes())
    start = data.index(b"\x93NUMPY")
    data[start : start + 6] = b"XXXXXX"
    path.write_bytes(bytes(data))

    with pytest.raises(VectorFileError, match="vectors.npy fails its checksum"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_vectors_that_are_not_float32(tmp_path: Path) -> None:
    path = _npz(tmp_path / "doubles.npz", vectors=_vectors().astype(np.float64))

    with pytest.raises(VectorFileError, match="float64"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_vectors_with_non_finite_values(tmp_path: Path) -> None:
    broken = _vectors()
    broken[1, 2] = np.nan
    path = _npz(tmp_path / "nan.npz", vectors=broken)

    with pytest.raises(VectorFileError, match="non-finite"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def _embedder(vectors: np.ndarray) -> FakeEmbedder:
    return FakeEmbedder({t: list(map(float, v)) for t, v in zip(TEXTS, vectors)}, dimension=4)


def test_check_against_accepts_an_embedder_that_reproduces_the_saved_vectors() -> None:
    check_against(_embedder(_vectors()), TEXTS, _vectors())


def test_check_against_refuses_other_weights_behind_the_same_name() -> None:
    other = _vectors()
    other[2] = [1.0, -1.0, 0.0, 0.5]

    with pytest.raises(VectorFileError, match="chunk 2"):
        check_against(_embedder(other), TEXTS, _vectors())


def test_check_against_embeds_first_middle_and_last_as_passages() -> None:
    texts = [f"text {i}" for i in range(9)]
    vectors = np.eye(9, 4, dtype=np.float32) + 0.5
    seen: list[list[str]] = []

    class _Recording(FakeEmbedder):
        def embed(self, batch: list[str]) -> list[list[float]]:
            seen.append(batch)
            return super().embed(batch)

        def embed_query(self, text: str) -> list[float]:
            raise AssertionError("passages were embedded as queries")

    geometry = {t: list(map(float, v)) for t, v in zip(texts, vectors)}
    check_against(_Recording(geometry, dimension=4), texts, vectors)

    assert seen == [["text 0", "text 4", "text 8"]]


def test_load_refuses_a_member_that_is_not_an_array(tmp_path: Path) -> None:
    """NpzFile returns the raw bytes of a member that is not an .npy file."""
    path = _saved(tmp_path)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("model", b"not an array")

    with pytest.raises(VectorFileError, match="model is not an array"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_a_compressed_member_that_does_not_decompress(tmp_path: Path) -> None:
    path = tmp_path / "compressed.npz"
    with path.open("wb") as f:
        np.savez_compressed(
            f, vectors=_vectors(), texts_sha256=np.array(texts_digest(TEXTS)), model=np.array(MODEL)
        )
    data = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("vectors.npy")
    header = info.header_offset
    name_length = int.from_bytes(data[header + 26 : header + 28], "little")
    extra_length = int.from_bytes(data[header + 28 : header + 30], "little")
    middle = header + 30 + name_length + extra_length + info.compress_size // 2
    data[middle : middle + 8] = bytes(b ^ 0xFF for b in data[middle : middle + 8])
    path.write_bytes(bytes(data))

    with pytest.raises(VectorFileError, match="vectors.npy"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


def test_load_refuses_a_vector_damaged_after_it_was_saved(tmp_path: Path) -> None:
    """A changed float still parses as a float: only the member's checksum can
    tell a damaged vector from a real one."""
    path = _saved(tmp_path)
    data = bytearray(path.read_bytes())
    value = np.float32(_vectors()[1, 2]).tobytes()
    at = data.index(value)
    data[at : at + 4] = np.float32(9.5).tobytes()
    path.write_bytes(bytes(data))

    with pytest.raises(VectorFileError, match="vectors.npy fails its checksum"):
        load_vectors(path, TEXTS, MODEL, dimension=4)


@pytest.mark.parametrize(
    "live, message",
    [
        ([[np.nan] * 4] * 3, "non-finite"),
        ([[1.0, 0.0, 0.0]] * 3, "shape"),
        ([[1.0, 0.0, 0.0, 0.0], [1.0], [1.0, 0.0, 0.0, 0.0]], "malformed"),
    ],
)
def test_check_against_refuses_live_vectors_it_cannot_compare(
    live: list[list[float]], message: str
) -> None:
    class _Returns:
        dimension = 4

        def embed(self, texts: list[str]) -> list[list[float]]:
            return live

        def embed_query(self, text: str) -> list[float]:
            raise AssertionError

    with pytest.raises(VectorFileError, match=message):
        check_against(_Returns(), TEXTS, _vectors())
