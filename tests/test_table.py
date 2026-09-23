"""ingest.table: one row per proposal, written in the same run as the chunks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ingest.chunk import Chunk
from ingest.proposal import Proposal, parse_proposal
from ingest.table import default_path, proposal_rows, table_report
from retrieval.dense import ChunkRecord, section_label

BODY = "## Introduction\n\nWhat this proposal does.\n"


def _proposal(filename: str, *fields: str, body: str = BODY) -> Proposal:
    return parse_proposal(filename, "# A title\n\n" + "\n".join(fields) + "\n\n" + body)


def _implemented(filename: str, *fields: str, body: str = BODY) -> Proposal:
    return _proposal(filename, "* Status: **Implemented (Swift 5.9)**", *fields, body=body)


def _record(chunk: Chunk) -> ChunkRecord:
    return ChunkRecord(
        se_number=1,
        filename="0001-a.md",
        title=None,
        section=chunk.heading,
        chunk_index=chunk.index,
        text=chunk.text,
    )


def test_the_table_lives_next_to_its_chunk_file() -> None:
    assert default_path(Path("data/chunks.jsonl")) == Path("data/chunks.proposals.jsonl")


def test_a_number_published_under_a_redirect_stub_too_has_one_row_owned_by_the_proposal() -> None:
    """SE-0519 has 0519-ref-mutableref-types.md and a 178-byte redirect,
    0519-borrow-inout-types.md, with no status and no sections."""
    stub = parse_proposal(
        "0519-borrow-inout-types.md",
        "This document was renamed. Please see [SE-0519](0519-ref-mutableref-types.md).\n",
    )
    real = _implemented("0519-ref-mutableref-types.md")

    rows = proposal_rows([stub, real])

    assert len(rows) == 1
    assert rows[0]["filename"] == "0519-ref-mutableref-types.md"
    assert rows[0]["other_files"] == ["0519-borrow-inout-types.md"]
    assert rows[0]["status"] == "implemented"
    assert rows[0]["chunk_count"] == 1


def test_two_files_that_are_both_the_proposal_are_refused_by_name() -> None:
    with pytest.raises(ValueError, match="0519-a.md, 0519-b.md"):
        proposal_rows([_implemented("0519-b.md"), _implemented("0519-a.md")])


def test_a_file_with_text_but_no_status_is_still_the_proposal() -> None:
    """Either row would hide the other's chunks from every lookup."""
    with pytest.raises(ValueError, match="SE-0519"):
        proposal_rows([_proposal("0519-a.md"), _implemented("0519-b.md")])


def test_a_file_with_a_status_and_no_sections_still_owns_its_number() -> None:
    """A status alone makes a file the proposal, even one whose text has no
    section yet, over a redirect stub whose name sorts first."""
    stub = parse_proposal("0519-a-stub.md", "Renamed: see [SE-0519](0519-b-real.md).\n")
    real = _implemented("0519-b-real.md", body="")

    [row] = proposal_rows([stub, real])

    assert (row["filename"], row["status"], row["chunk_count"]) == (
        "0519-b-real.md",
        "implemented",
        0,
    )
    assert row["other_files"] == ["0519-a-stub.md"]


def test_two_files_with_a_status_are_refused_even_when_only_one_has_text() -> None:
    with pytest.raises(ValueError, match="0519-a.md, 0519-b.md"):
        proposal_rows([_implemented("0519-a.md", body=""), _implemented("0519-b.md")])


def test_a_file_with_no_number_in_its_name_has_no_row() -> None:
    rows = proposal_rows([_implemented("README.md"), _implemented("0001-a.md")])

    assert [row["se_number"] for row in rows] == [1]


def test_rows_are_sorted_by_number() -> None:
    rows = proposal_rows([_implemented("0300-c.md"), _implemented("0002-a.md")])

    assert [row["se_number"] for row in rows] == [2, 300]


def test_one_person_is_one_key_whatever_the_case_or_trailing_slash_of_their_link() -> None:
    rows = proposal_rows(
        [
            _implemented("0001-a.md", "* Author: [Doug Gregor](https://github.com/DougGregor/)"),
            _implemented("0002-b.md", "* Author: [Douglas Gregor](https://github.com/douggregor)"),
            _implemented(
                "0003-c.md", "* Review Manager: [Doug Gregor](https://github.com/DougGregor)"
            ),
        ]
    )

    assert rows[0]["authors"] == [
        {"name": "Doug Gregor", "url": "https://github.com/DougGregor/", "person": "douggregor"}
    ]
    assert rows[1]["authors"][0]["person"] == "douggregor"
    assert rows[2]["review_managers"][0]["person"] == "douggregor"


def test_a_name_written_without_its_link_joins_the_one_person_written_that_way() -> None:
    """SE-0108 and SE-0111 write Austin Zheng with no link; other proposals
    link him. SE-0146's review manager is Daniel Dunbar with no link."""
    rows = proposal_rows(
        [
            _implemented("0001-a.md", "* Author: [Austin Zheng](https://github.com/austinzheng)"),
            _implemented("0108-b.md", "* Author: Austin Zheng"),
            _implemented("0146-c.md", "* Review Manager: Daniel Dunbar"),
            _implemented("0200-d.md", "* Author: [Daniel Dunbar](https://github.com/ddunbar)"),
        ]
    )

    assert rows[1]["authors"][0]["person"] == "austinzheng"
    assert rows[2]["review_managers"][0]["person"] == "ddunbar"


def test_a_nickname_or_an_accent_does_not_stop_a_name_joining_its_person() -> None:
    rows = proposal_rows(
        [
            _implemented(
                "0001-a.md", "* Author: [Konrad 'ktoso' Malawski](https://github.com/ktoso)"
            ),
            _implemented("0002-b.md", "* Author: Konrad Malawski"),
            _implemented("0003-c.md", "* Author: [Boris Bügling](https://github.com/neonichu)"),
            _implemented("0004-d.md", "* Author: Boris Bugling"),
        ]
    )

    assert rows[1]["authors"][0]["person"] == "ktoso"
    assert rows[3]["authors"][0]["person"] == "neonichu"


def test_a_name_written_for_two_people_without_a_link_joins_neither() -> None:
    rows = proposal_rows(
        [
            _implemented("0001-a.md", "* Author: [John Smith](https://github.com/jsmith)"),
            _implemented("0002-b.md", "* Author: [John Smith](https://github.com/johnsmith2)"),
            _implemented("0003-c.md", "* Author: John Smith"),
        ]
    )

    assert rows[2]["authors"][0]["person"] == "name:john smith"


def test_a_link_that_is_not_a_github_profile_counts_as_no_link() -> None:
    rows = proposal_rows(
        [
            _implemented("0001-a.md", "* Author: [Doug Gregor](https://github.com/DougGregor)"),
            _implemented("0002-b.md", "* Author: [Doug Gregor](https://example.com/doug)"),
            _implemented("0003-c.md", "* Author: [Ann Other](https://github.com/Ann_Other)"),
        ]
    )

    assert rows[1]["authors"][0] == {
        "name": "Doug Gregor",
        "url": "https://example.com/doug",
        "person": "douggregor",
    }
    assert rows[2]["authors"][0]["person"] == "name:ann other"


def test_a_name_no_one_links_is_keyed_by_its_folded_form() -> None:
    """SE-0026's David Scrève is linked nowhere in the corpus."""
    rows = proposal_rows(
        [
            _implemented("0026-a.md", "* Author: David Scrève"),
            _implemented("0027-b.md", "* Author: David Screve"),
        ]
    )

    assert rows[0]["authors"][0]["person"] == "name:david screve"
    assert rows[1]["authors"][0]["person"] == "name:david screve"


def test_every_header_field_the_tools_read_is_in_the_row() -> None:
    row = proposal_rows(
        [
            _implemented(
                "0252-keypath-dynamic-member-lookup.md",
                "* Authors: [Doug Gregor](https://github.com/DougGregor), and friends",
                "* Review Manager: [Ted Kremenek](https://github.com/tkremenek)",
                "* Previous Proposal: [SE-0195](0195-dynamic-member-lookup.md)",
                "* Previous Revision: [1](https://github.com/swiftlang/swift-evolution/blob/a1/"
                "proposals/0252-keypath-dynamic-member-lookup.md)",
            )
        ]
    )[0]

    assert row["title"] == "A title"
    assert row["status_raw"] == "Implemented (Swift 5.9)"
    assert row["swift_version"] == "5.9"
    assert row["author_notes"] == ["and friends"]
    assert row["review_manager_raw"] == "[Ted Kremenek](https://github.com/tkremenek)"
    assert row["relations"] == [{"kind": "previous", "se_number": 195}]
    assert row["revision_links"] == [
        "https://github.com/swiftlang/swift-evolution/blob/a1/proposals/"
        "0252-keypath-dynamic-member-lookup.md"
    ]


def test_sections_are_the_top_level_names_citations_use_in_chunk_order() -> None:
    proposal = _implemented(
        "0001-a.md",
        body=(
            "## Motivation\n\nWhy.\n\n"
            "## Detailed design\n\n### Syntax\n\nHow.\n\n### Semantics\n\nWhat.\n\n"
            "## Motivation\n\nWhy, again.\n"
        ),
    )

    row = proposal_rows([proposal])[0]

    assert row["sections"] == ["Motivation", "Detailed design"]
    labels = [section_label(_record(c)) for c in proposal.chunks]
    assert "Detailed design" not in labels
    for section in row["sections"]:
        assert any(label == section or label.startswith(section + " > ") for label in labels)


def test_a_chunk_with_no_heading_is_listed_under_the_label_it_is_cited_by() -> None:
    proposal = replace(
        _implemented("0001-a.md"),
        chunks=[Chunk(heading="", text="Before any heading.", index=0)],
    )

    row = proposal_rows([proposal])[0]

    assert row["sections"] == [section_label(_record(proposal.chunks[0]))] == ["Introduction"]


def test_the_report_names_the_fold_and_every_count_the_tools_filter_by() -> None:
    rows = proposal_rows(
        [
            parse_proposal("0519-stub.md", "Renamed.\n"),
            _implemented("0519-real.md", "* Author: [Doug Gregor](https://github.com/DougGregor)"),
            _proposal(
                "0110-a.md",
                "* Status: **Implemented**",
                "* Author: [Douglas Gregor](https://github.com/douggregor)",
            ),
            _proposal(
                "0120-b.md",
                "* Status: **Rejected**",
                "* Review Manager: [Doug Gregor](https://github.com/DougGregor)",
            ),
        ]
    )

    report = table_report(rows)

    assert report == [
        "SE-0519 is 0519-real.md, also published as 0519-stub.md",
        "status: 2 values, missing for 0",
        "swift_version: 1 values, missing for 2: 1 never shipped, 1 implemented or previewing "
        "(SE-0110)",
        "people: 1 (1 authors, 1 review managers)",
        "people written more than one way: 1",
        "  douggregor: Doug Gregor (2), Douglas Gregor (1); authored 2, managed 1",
        "sections per proposal: median 1, most 1",
    ]
