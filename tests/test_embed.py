"""ingest.embed: embedding the chunk index once, with FakeEmbedder, no model."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

import retrieval.embeddings
from ingest.embed import embed_texts, main
from retrieval.dense import embedding_text, load_chunk_records
from retrieval.embeddings import FakeEmbedder
from retrieval.vectors import default_path, load_vectors


def _geometry(texts: list[str]) -> dict[str, list[float]]:
    return {text: [float(i), 1.0, -float(i)] for i, text in enumerate(texts)}


def test_embedding_a_step_at_a_time_gives_the_same_vectors_as_one_call() -> None:
    texts = [f"text {i}" for i in range(7)]
    embedder = FakeEmbedder(_geometry(texts), dimension=3)

    stepped = embed_texts(texts, embedder, step=3, log=io.StringIO())

    assert stepped.dtype == np.float32
    np.testing.assert_array_equal(stepped, np.array(embedder.embed(texts), dtype=np.float32))


def test_progress_is_reported_after_every_step() -> None:
    texts = [f"text {i}" for i in range(5)]
    log = io.StringIO()

    embed_texts(texts, FakeEmbedder(_geometry(texts), dimension=3), step=2, log=log)

    assert [line.split(" in ")[0] for line in log.getvalue().splitlines()] == [
        "embedded 2/5",
        "embedded 4/5",
        "embedded 5/5",
    ]


def test_main_writes_vectors_the_app_can_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = tmp_path / "chunks.jsonl"
    rows = [
        {
            "se_number": n,
            "filename": f"{n:04d}-x.md",
            "title": f"Proposal {n}",
            "section": "Introduction",
            "chunk_index": 0,
            "text": f"text of proposal {n}",
        }
        for n in (1, 2)
    ]
    chunks.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    texts = [embedding_text(r) for r in load_chunk_records(chunks)]

    class _Fake(FakeEmbedder):
        MODEL_NAME = "fake/model"

        def __init__(self) -> None:
            super().__init__(_geometry(texts), dimension=3)

    monkeypatch.setattr(retrieval.embeddings, "FastEmbedEmbedder", _Fake)

    assert main([str(chunks)]) == 0

    loaded = load_vectors(default_path(chunks), texts, "fake/model", dimension=3)
    np.testing.assert_array_equal(loaded, np.array(list(_geometry(texts).values())))


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["missing.jsonl"], "is not a chunk file"),
        (["chunks.jsonl", "--out", "."], "is a directory"),
        (["chunks.jsonl", "--out", "nowhere/vectors.npz"], "is not a directory"),
        (["chunks.jsonl", "--out", "chunks.jsonl/vectors.npz"], "is not a directory"),
        (["chunks.jsonl", "--out", "locked/vectors.npz"], "cannot write next to"),
    ],
)
def test_a_bad_path_is_refused_before_the_model_loads(
    arguments: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ten minutes of embedding lost to a typo in --out is the failure this prevents."""

    class _NoModel(FakeEmbedder):
        def __init__(self) -> None:
            raise AssertionError("the model loaded before the paths were checked")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "chunks.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "locked").mkdir(mode=0o500)
    monkeypatch.setattr(retrieval.embeddings, "FastEmbedEmbedder", _NoModel)

    with pytest.raises(SystemExit) as exit:
        main(arguments)

    assert exit.value.code == 2
    assert message in capsys.readouterr().err
