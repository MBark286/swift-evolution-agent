"""End-to-end: fixtures on disk to a chunk index artifact, and every chunk can cite itself."""

from __future__ import annotations

import json
from pathlib import Path

from ingest.build_index import build_index
from ingest.source import LocalProposalSource

FIXTURES = Path(__file__).parent / "fixtures" / "proposals"


def test_build_index_writes_one_line_per_chunk(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    source = LocalProposalSource(FIXTURES)

    written = build_index(source, output)

    lines = output.read_text(encoding="utf-8").splitlines()
    assert written == len(lines)
    assert written > 0


def test_every_chunk_carries_full_citation_metadata(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    for line in output.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        assert record["filename"]
        assert isinstance(record["se_number"], int)
        assert record["text"]


def test_malformed_proposal_still_contributes_chunks(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    malformed = [r for r in records if r["filename"] == "0999-malformed.md"]
    assert malformed
    assert malformed[0]["title"] is None


def test_redirect_stub_proposal_contributes_zero_chunks(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    stub_chunks = [r for r in records if r["filename"] == "0519-redirect-stub.md"]
    assert stub_chunks == []


def test_every_section_label_is_empty_or_meaningful(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    for line in output.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        assert record["section"] == "" or record["section"].strip()


def test_every_chunk_text_has_balanced_fence_markers(tmp_path: Path) -> None:
    """Except the deliberately-malformed fixture: see test_unclosed_fence_in_source_never_crashes
    in test_chunk.py for why an odd total of ``` markers in the source can't be "balanced"."""
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    for line in output.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["filename"] == "0496-unclosed-fence.md":
            continue
        assert record["text"].count("```") % 2 == 0


def test_chunk_record_includes_authors_and_review_manager(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    with_authors = [r for r in records if r["filename"] == "0321-multi-author-continuation.md"]
    assert with_authors
    assert with_authors[0]["authors"] == [
        {"name": "Whitney Imura", "url": "https://github.com/whitneyimura"},
        {"name": "Mattt Zmuda", "url": "https://github.com/mattt"},
    ]
    assert with_authors[0]["review_manager"] == {
        "name": "Tom Doron",
        "url": "https://github.com/tomerd",
    }
