"""agent.tools.table: the per-proposal table, refused unless it describes the
chunks it is loaded with."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agent.tools.table import (
    REBUILD_COMMAND,
    ProposalTable,
    Relation,
    TableFileError,
    TableMismatch,
)
from ingest.build_index import build_index
from ingest.source import LocalProposalSource
from retrieval.dense import ChunkRecord, load_chunk_records

FILES = {
    "0195-dynamic-member-lookup.md": (
        "* Author: [Chris Lattner](https://github.com/lattner)",
        "* Review Manager: [Ted Kremenek](https://github.com/tkremenek)",
        "* Status: **Implemented (Swift 4.2)**",
    ),
    "0252-keypath-dynamic-member-lookup.md": (
        "* Authors: [Doug Gregor](https://github.com/DougGregor), "
        "[Konrad 'ktoso' Malawski](https://github.com/ktoso)",
        "* Review Manager: [Ted Kremenek](https://github.com/tkremenek)",
        "* Status: **Implemented (Swift 5.1)**",
        "* Previous Proposal: [SE-0195](0195-dynamic-member-lookup.md)",
    ),
    "0262-a.md": (
        "* Author: [Douglas Gregor](https://github.com/douggregor/)",
        "* Status: **Rejected**",
        "* Superseded by: [SE-0498](0498-b.md)",
        "* Next Proposal: [SE-0498](0498-b.md)",
    ),
    "0498-b.md": (
        "* Author: Konrad Malawski",
        "* Review Manager: [Doug Gregor](https://github.com/DougGregor)",
        "* Status: **Implemented (Swift 6.2)**",
        "* Previous Proposal: [SE-0262](0262-a.md)",
    ),
}


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, list[ChunkRecord]]:
    """A table and its chunks, written by one ingest run."""
    source = tmp_path / "proposals"
    source.mkdir()
    for name, fields in FILES.items():
        body = "## Introduction\n\nWhat it does.\n\n## Detailed design\n\nHow.\n"
        (source / name).write_text(
            "# Title " + name[:4] + "\n\n" + "\n".join(fields) + "\n\n" + body
        )
    (source / "0519-stub.md").write_text("Renamed: see [SE-0519](0519-real.md).\n")
    (source / "0519-real.md").write_text(
        "# Real\n\n* Status: **Implemented (Swift 6.0)**\n\n## Introduction\n\nText.\n"
    )
    chunks = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(source), chunks)
    return tmp_path / "chunks.proposals.jsonl", load_chunk_records(chunks)


Rows = list[dict[str, Any]]


def _rewrite(path: Path, edit: Callable[[Rows], Rows]) -> None:
    rows = edit([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_a_table_loads_against_the_chunks_written_with_it(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    path, chunks = built

    table = ProposalTable.load(path, chunks)

    assert sorted(table.rows) == [195, 252, 262, 498, 519]
    assert table.number_range == (195, 519)
    assert table.digest == hashlib.sha256(path.read_bytes()).hexdigest()
    real = table.get(519)
    assert real is not None
    assert (real.filename, real.other_files) == ("0519-real.md", ("0519-stub.md",))
    assert table.get(1) is None


def test_every_spelling_of_a_person_is_one_person_with_every_form(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    table = ProposalTable.load(*built)

    doug = table.people["douggregor"]
    assert doug.handle == "douggregor"
    assert doug.names == ("Doug Gregor", "Douglas Gregor")
    assert doug.forms == {"doug gregor", "douglas gregor", "douggregor"}
    assert (doug.authored, doug.managed) == ((252, 262), (498,))
    konrad = table.people["ktoso"]
    assert konrad.forms == {"konrad malawski", "ktoso"}
    assert konrad.authored == (252, 498)


def test_a_relation_is_derived_in_reverse_unless_the_proposal_states_it(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    table = ProposalTable.load(*built)

    assert table.relations_of(195) == [Relation("later", 252)]
    assert table.relations_of(262) == [Relation("superseded_by", 498), Relation("next", 498)]
    assert table.relations_of(498) == [Relation("previous", 262), Relation("supersedes", 262)]
    assert table.relations_of(1) == []


def test_a_missing_table_names_the_command_that_builds_it(tmp_path: Path) -> None:
    with pytest.raises(TableFileError, match=REBUILD_COMMAND):
        ProposalTable.load(tmp_path / "chunks.proposals.jsonl", [])


@pytest.mark.parametrize(
    ("content", "complaint"),
    [
        (b"not json\n", "line 1 is not JSON"),
        (b"\xff\xfe\n", "is not UTF-8"),
        (b"[1, 2]\n", "line 1 is not a JSON object"),
    ],
)
def test_a_file_that_is_not_a_table_is_refused(
    tmp_path: Path, content: bytes, complaint: str
) -> None:
    path = tmp_path / "chunks.proposals.jsonl"
    path.write_bytes(content)

    with pytest.raises(TableFileError, match=complaint):
        ProposalTable.load(path, [])


@pytest.mark.parametrize(
    ("edit", "complaint"),
    [
        (lambda row: row.pop("chunk_count"), "has no chunk_count"),
        (lambda row: row.update(se_number="195"), "se_number is not an integer"),
        (lambda row: row.update(chunk_count=True), "chunk_count is not an integer"),
        (lambda row: row.update(title=3), "title is not a string or null"),
        (lambda row: row.update(sections=["A", 1]), "sections is not a list of strings"),
        (lambda row: row.update(authors="Doug"), "authors is not a list"),
        (lambda row: row["relations"].append({"kind": "next"}), r"relations\[0\] has no se_number"),
    ],
)
def test_a_row_without_a_field_or_with_a_wrong_type_is_refused_by_line_and_field(
    built: tuple[Path, list[ChunkRecord]],
    edit: Callable[[dict[str, Any]], object],
    complaint: str,
) -> None:
    path, chunks = built

    def first_row(rows: Rows) -> Rows:
        edit(rows[0])
        return rows

    _rewrite(path, first_row)

    with pytest.raises(TableFileError, match=f"line 1.*{complaint}"):
        ProposalTable.load(path, chunks)


@pytest.mark.parametrize(
    ("field", "complaint"),
    [("se_number", "two rows for SE-0195"), ("filename", "two rows for 0195-")],
)
def test_two_rows_for_one_number_or_one_file_are_refused(
    built: tuple[Path, list[ChunkRecord]], field: str, complaint: str
) -> None:
    path, chunks = built

    def duplicate(rows: Rows) -> Rows:
        return [
            *rows,
            {**rows[1], "se_number": 999, "filename": "0999-x.md", field: rows[0][field]},
        ]

    _rewrite(path, duplicate)

    with pytest.raises(TableFileError, match=complaint):
        ProposalTable.load(path, chunks)


def test_a_row_counting_other_chunks_than_the_chunk_file_has_is_a_mismatch(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    path, chunks = built
    fewer = [c for c in chunks if not (c.se_number == 252 and c.chunk_index == 1)]

    with pytest.raises(TableMismatch, match="SE-0252's row counts 2 chunks of .*has 1") as e:
        ProposalTable.load(path, fewer)
    assert REBUILD_COMMAND in str(e.value)


def test_a_numbered_file_with_chunks_and_no_row_is_a_mismatch(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    path, chunks = built
    extra = replace(chunks[0], filename="0600-new.md", se_number=600)

    with pytest.raises(TableMismatch, match="0600-new.md has 1 chunks and no row"):
        ProposalTable.load(path, [*chunks, extra])


def test_chunks_under_a_file_the_table_lists_as_another_files_alias_are_a_mismatch(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    """A redirect stub that grew text would be hidden behind the real row."""
    path, chunks = built
    stub = replace(chunks[0], filename="0519-stub.md", se_number=519)

    with pytest.raises(TableMismatch, match="0519-stub.md has 1 chunks and no row"):
        ProposalTable.load(path, [*chunks, stub])


@pytest.mark.parametrize(
    ("field", "value", "complaint"),
    [
        ("title", "Another title", "title is 'Title 0195', its chunks' 'Another title'"),
        ("status", "rejected", "status is 'implemented', its chunks' 'rejected'"),
        ("swift_version", "4.1", "swift_version is '4.2', its chunks' '4.1'"),
        ("se_number", 196, "number is 195, its chunks' 196"),
    ],
)
def test_a_chunk_that_says_something_else_about_its_proposal_is_a_mismatch(
    built: tuple[Path, list[ChunkRecord]], field: str, value: object, complaint: str
) -> None:
    path, chunks = built
    changed = [replace(c, **{field: value}) if c.se_number == 195 else c for c in chunks]

    with pytest.raises(
        TableMismatch, match=f"0195-dynamic-member-lookup.md: the row's {complaint}"
    ):
        ProposalTable.load(path, changed)


def test_a_mismatch_names_the_first_three_differences_and_counts_the_rest(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    path, chunks = built

    with pytest.raises(TableMismatch, match=r"and 2 more\. Rebuild both with") as e:
        ProposalTable.load(path, [])

    message = str(e.value)
    assert all(f"SE-{n:04d}'s row counts" in message for n in (195, 252, 262))
    assert "SE-0498" not in message and "SE-0519" not in message


def test_a_line_separator_inside_a_heading_does_not_split_its_row(tmp_path: Path) -> None:
    """json.dumps(ensure_ascii=False) writes U+2028, U+2029 and U+0085 raw,
    and str.splitlines() would end a line at each. SE-0187's text has U+2028."""
    source = tmp_path / "proposals"
    source.mkdir()
    heading = "Prior art: `mapMaybe`\u2028in Haskell\u2029and\u0085elsewhere"
    (source / "0187-a.md").write_text(
        f"# T\n\n* Status: **Implemented (Swift 4.1)**\n\n## {heading}\n\nText.\n",
        encoding="utf-8",
    )
    chunks = tmp_path / "chunks.jsonl"
    build_index(LocalProposalSource(source), chunks)

    table = ProposalTable.load(tmp_path / "chunks.proposals.jsonl", load_chunk_records(chunks))

    row = table.get(187)
    assert row is not None and row.sections == (heading,)


def test_a_table_with_windows_line_endings_loads(built: tuple[Path, list[ChunkRecord]]) -> None:
    path, chunks = built
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))

    assert len(ProposalTable.load(path, chunks).rows) == 5


@pytest.mark.parametrize(
    "line",
    ['{"se_number": ' + "9" * 5000 + "}", "[" * 100_000 + "]" * 100_000],
)
def test_json_python_cannot_decode_is_refused_as_not_a_table(tmp_path: Path, line: str) -> None:
    """An integer past Python's 4300-digit limit raises ValueError, and deep
    nesting RecursionError, neither of them a JSONDecodeError."""
    path = tmp_path / "chunks.proposals.jsonl"
    path.write_text(line + "\n")

    with pytest.raises(TableFileError, match="line 1 is not JSON"):
        ProposalTable.load(path, [])


def test_chunks_whose_file_name_has_no_number_are_not_checked(
    built: tuple[Path, list[ChunkRecord]],
) -> None:
    path, chunks = built
    unnumbered = replace(chunks[0], filename="README.md", se_number=None)

    table = ProposalTable.load(path, [*chunks, unnumbered])

    assert len(table.rows) == 5


def test_an_empty_table_has_no_number_range(tmp_path: Path) -> None:
    path = tmp_path / "chunks.proposals.jsonl"
    path.write_text("")

    assert ProposalTable.load(path, []).number_range is None
