"""Dense retrieval: embed chunks once, store them in Qdrant, search by
cosine similarity against a query's embedding.

Qdrant runs in local-path mode - an embedded, file-backed store, no server
process to run or deploy. This module only does dense search; BM25 and
fusion/reranking are a separate PR.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .embeddings import Embedder

_COLLECTION = "chunks"


@dataclass(frozen=True)
class ChunkRecord:
    se_number: int | None
    filename: str
    title: str | None
    section: str
    chunk_index: int
    text: str
    status: str | None = None
    swift_version: str | None = None


@dataclass(frozen=True)
class SearchResult:
    chunk: ChunkRecord
    score: float


def context_header(record: ChunkRecord) -> str:
    """ "SE-0296 — Async/await | implemented | Swift 5.5 | Introduction": a
    compact identity line naming the proposal a chunk belongs to. BM25,
    dense embeddings, and the cross-encoder reranker all score chunk text,
    not metadata - and a proposal's own body almost never repeats its own
    number or title (see retrieval.se_lookup's docstring for the measured
    evidence). Without this line in the scored text, none of the three can
    tell a proposal's own content apart from another proposal's passing
    mention of it. Missing fields are omitted, never printed as "None"."""
    number = f"SE-{record.se_number:04d}" if record.se_number is not None else "unknown"
    identity = f"{number} — {record.title}" if record.title else number
    parts = [identity]
    if record.status:
        parts.append(record.status)
    if record.swift_version:
        parts.append(f"Swift {record.swift_version}")
    parts.append(section_label(record))
    return " | ".join(parts)


def section_label(record: ChunkRecord) -> str:
    """The section name a chunk is shown and cited under. A proposal's
    preamble, the text before its first heading, has no section of its own and
    is labelled "Introduction", so anything that matches a citation against
    a chunk has to compare against this, not against `record.section`."""
    return record.section or "Introduction"


def load_chunk_records(index_path: Path) -> list[ChunkRecord]:
    """Read the JSONL artifact ingest.build_index produces into ChunkRecords."""
    records = []
    with index_path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            records.append(
                ChunkRecord(
                    se_number=data["se_number"],
                    filename=data["filename"],
                    title=data["title"],
                    section=data["section"],
                    chunk_index=data["chunk_index"],
                    text=data["text"],
                    status=data.get("status"),
                    swift_version=data.get("swift_version"),
                )
            )
    return records


class DenseRetriever:
    """search() never raises on an empty result, but raises RuntimeError if called
    before build(). build() embeds first and only replaces the index once that
    succeeds, so a failed build (the slow, failure-prone step) leaves any
    previous good index in place rather than swapping it for an empty one."""

    def __init__(self, embedder: Embedder, client: QdrantClient) -> None:
        self._embedder = embedder
        self._client = client
        self._records: dict[int, ChunkRecord] = {}
        self._built = False

    def build(self, records: list[ChunkRecord]) -> None:
        """Embed every record's context_header + text, then (re)populate the
        collection. Replaces any prior index. Embedding the header too, not
        just text, matters for the same reason it matters to BM25 (see
        context_header's docstring): a proposal's own body almost never
        names itself, so without it a query naming a proposal directly has
        no lexical or semantic signal pointing at that proposal's own
        chunks specifically."""
        vectors = self._embedder.embed(
            [f"{context_header(record)}\n{record.text}" for record in records]
        )

        if self._client.collection_exists(_COLLECTION):
            self._client.delete_collection(_COLLECTION)
        self._client.create_collection(
            collection_name=_COLLECTION,
            vectors_config=VectorParams(size=self._embedder.dimension, distance=Distance.COSINE),
        )

        new_records: dict[int, ChunkRecord] = {}
        points = []
        for i, (record, vector) in enumerate(zip(records, vectors, strict=True)):
            new_records[i] = record
            points.append(PointStruct(id=i, vector=vector, payload={}))
        if points:
            self._client.upsert(collection_name=_COLLECTION, points=points)
        self._records = new_records
        self._built = True

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        if not self._built:
            raise RuntimeError("DenseRetriever.search() called before build()")

        query_vector = self._embedder.embed_query(query)
        response = self._client.query_points(
            collection_name=_COLLECTION, query=query_vector, limit=k
        )
        results = []
        for hit in response.points:
            assert isinstance(hit.id, int)  # point ids are always ints; see build()
            results.append(SearchResult(chunk=self._records[hit.id], score=hit.score))
        return results
