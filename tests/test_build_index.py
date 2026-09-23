"""End-to-end: fixtures on disk to a chunk index artifact, and every chunk can cite itself."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingest.build_index import build_index, main
from ingest.source import LocalProposalSource

FIXTURES = Path(__file__).parent / "fixtures" / "proposals"


def test_build_index_writes_one_line_per_chunk(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    source = LocalProposalSource(FIXTURES)

    written, _ = build_index(source, output)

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


def test_chunk_rows_leave_people_to_the_table(tmp_path: Path) -> None:
    """One copy of the authors and review managers, in the table, so two
    copies cannot drift apart. Nothing that reads chunks used them."""
    output = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(FIXTURES), output)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert all("authors" not in r and "review_managers" not in r for r in records)
    rows = [json.loads(line) for line in (tmp_path / "chunks.proposals.jsonl").open()]
    [row] = [r for r in rows if r["filename"] == "0321-multi-author-continuation.md"]
    assert row["authors"] == [
        {
            "name": "Whitney Imura",
            "url": "https://github.com/whitneyimura",
            "person": "whitneyimura",
        },
        {"name": "Mattt Zmuda", "url": "https://github.com/mattt", "person": "mattt"},
    ]
    assert row["review_managers"] == [
        {"name": "Tom Doron", "url": "https://github.com/tomerd", "person": "tomerd"}
    ]


def test_the_table_is_written_next_to_the_chunks_with_one_row_per_number(tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"

    written, rows = build_index(LocalProposalSource(FIXTURES), output)

    table = [json.loads(line) for line in (tmp_path / "chunks.proposals.jsonl").open()]
    assert table == rows
    numbers = sorted({int(p.name[:4]) for p in FIXTURES.glob("*.md")})
    assert [row["se_number"] for row in table] == numbers
    assert sum(row["chunk_count"] for row in table) == written


def test_the_table_can_be_written_elsewhere(tmp_path: Path) -> None:
    elsewhere = tmp_path / "tables" / "t.jsonl"
    elsewhere.parent.mkdir()

    build_index(LocalProposalSource(FIXTURES), tmp_path / "chunks.jsonl", proposals_path=elsewhere)

    assert elsewhere.exists()
    assert not (tmp_path / "chunks.proposals.jsonl").exists()


def test_a_corpus_the_table_refuses_leaves_no_chunk_file_behind(tmp_path: Path) -> None:
    source = tmp_path / "proposals"
    source.mkdir()
    for name in ("0519-a.md", "0519-b.md"):
        (source / name).write_text("# T\n\n* Status: **Accepted**\n\n## Introduction\n\nText.\n")
    output = tmp_path / "chunks.jsonl"

    with pytest.raises(ValueError, match="0519-a.md, 0519-b.md"):
        build_index(LocalProposalSource(source), output)

    assert not output.exists()
    assert not (tmp_path / "chunks.proposals.jsonl").exists()


def test_a_table_path_that_cannot_be_written_leaves_the_previous_chunk_file(
    tmp_path: Path,
) -> None:
    output = tmp_path / "chunks.jsonl"
    output.write_text("the previous build\n")

    with pytest.raises(FileNotFoundError):
        build_index(
            LocalProposalSource(FIXTURES), output, proposals_path=tmp_path / "missing" / "t.jsonl"
        )

    assert output.read_text() == "the previous build\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["chunks.jsonl"]


def test_the_command_reports_what_the_table_holds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "chunks.jsonl"

    assert main([str(FIXTURES), str(output), "--proposals", str(tmp_path / "t.jsonl")]) == 0

    out = capsys.readouterr().out
    assert f"proposal rows to {tmp_path / 't.jsonl'}" in out
    assert "  status: " in out
    assert "  people: " in out
