"""Embed the chunk index once and save the vectors next to it.

Run as: python -m ingest.embed <chunks.jsonl> [--out PATH]

Takes about ten minutes on the real corpus (retrieval.embeddings says why
batching does not make it faster), which is why it is a step of its own: the
app loads what this writes and never embeds the corpus itself. The output
defaults to retrieval.vectors.default_path(), which is where the app looks.
Prints progress to stderr, because ten silent minutes look like a hang.

Failure modes: a missing chunk file, or an output path whose directory does
not exist, cannot be written to, or that names a directory, is a usage error
before anything loads. A malformed chunk file raises while it is read, and a
model that cannot be downloaded raises from fastembed, both before any
embedding. Everything that can fail after that fails before the output file
is touched: it is written to a temporary file and renamed into place (see
retrieval.vectors.save_vectors).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from retrieval.dense import embedding_text, load_chunk_records
from retrieval.embeddings import Embedder
from retrieval.vectors import default_path, save_vectors


def embed_texts(
    texts: list[str], embedder: Embedder, step: int = 500, log: TextIO = sys.stderr
) -> NDArray[np.float32]:
    """`embedder.embed(texts)` as an (n, dimension) float32 array, a `step` at a
    time so that progress can be reported. Cutting the list does not change a
    vector: every embedder here embeds each text on its own."""
    vectors = np.zeros((len(texts), embedder.dimension), dtype=np.float32)
    started = time.monotonic()
    for begin in range(0, len(texts), step):
        end = min(begin + step, len(texts))
        vectors[begin:end] = embedder.embed(texts[begin:end])
        elapsed = time.monotonic() - started
        print(f"embedded {end}/{len(texts)} in {elapsed:.0f}s", file=log, flush=True)
    return vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path)
    parser.add_argument("--out", type=Path, help="defaults to <chunks>.vectors.npz")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    out: Path = args.out or default_path(args.chunks_path)
    if not args.chunks_path.is_file():
        parser.error(f"{args.chunks_path} is not a chunk file; build it with ingest.build_index")
    if out.is_dir():
        parser.error(f"{out} is a directory; --out names the file to write")
    if not out.parent.is_dir():
        parser.error(f"{out.parent} is not a directory")
    probe = out.with_name(out.name + ".tmp")
    try:
        probe.touch()
        probe.unlink()
    except OSError as e:
        parser.error(f"cannot write next to {out}: {e}")

    from retrieval.embeddings import FastEmbedEmbedder

    texts = [embedding_text(record) for record in load_chunk_records(args.chunks_path)]
    vectors = embed_texts(texts, FastEmbedEmbedder())
    save_vectors(out, vectors, texts, FastEmbedEmbedder.MODEL_NAME)
    print(f"wrote {len(texts)} vectors to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
