"""Header parsing against fixtures that reproduce real formatting quirks."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingest.headers import parse_header, se_number_from_filename

FIXTURES = Path(__file__).parent / "fixtures" / "proposals"


def _read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _synthetic_header(status_line: str, authors_line: str = "[Someone](https://x/example)") -> str:
    return (
        "# Title\n\n"
        "* Proposal: [SE-0001](0001-x.md)\n"
        f"* Authors: {authors_line}\n"
        "* Review Manager: [Someone Else](https://x/example)\n"
        f"* Status: {status_line}\n\n"
        "## Introduction\n"
    )


def test_se_number_from_filename() -> None:
    assert se_number_from_filename("0321-multi-author-continuation.md") == 321


def test_se_number_from_filename_returns_none_without_a_number_prefix() -> None:
    assert se_number_from_filename("readme.md") is None


def test_proposal_without_review_manager() -> None:
    header = parse_header(_read("0001-no-review-manager.md"))
    assert header.title == "Allow (most) keywords as argument labels"
    assert header.status == "implemented"
    assert header.swift_version == "2.2"
    assert header.review_manager is None
    assert [a.name for a in header.authors] == ["Doug Gregor"]


def test_multi_author_continuation_line() -> None:
    header = parse_header(_read("0321-multi-author-continuation.md"))
    assert [a.name for a in header.authors] == ["Whitney Imura", "Mattt Zmuda"]
    assert header.review_manager is not None
    assert header.review_manager.name == "Tom Doron"


def test_status_with_bold_closing_mid_sentence() -> None:
    header = parse_header(_read("0442-partially-implemented-bold-glitch.md"))
    assert header.status == "partially implemented"
    assert header.swift_version == "5.2"
    assert header.status_raw is not None
    assert "manifest" in header.status_raw


def test_active_review_has_no_swift_version() -> None:
    header = parse_header(_read("0500-active-review-no-version.md"))
    assert header.status == "active review"
    assert header.swift_version is None


def test_withdrawn_status() -> None:
    header = parse_header(_read("0030-withdrawn.md"))
    assert header.status == "withdrawn"
    assert header.swift_version is None


def test_malformed_proposal_degrades_gracefully() -> None:
    header = parse_header(_read("0999-malformed.md"))
    assert header.title is None
    assert header.status is None
    assert header.authors == []
    assert header.review_manager is None


def test_double_space_after_status_colon() -> None:
    header = parse_header(_read("0800-double-space-status.md"))
    assert header.status == "implemented"
    assert header.swift_version == "5.0"


def test_redirect_stub_has_no_title_status_or_authors() -> None:
    header = parse_header(_read("0519-redirect-stub.md"))
    assert header.title is None
    assert header.status is None
    assert header.authors == []
    assert header.review_manager is None


def test_plural_authors_field_with_a_single_author() -> None:
    header = parse_header(_read("0500-active-review-no-version.md"))
    assert [a.name for a in header.authors] == ["Someone"]


def test_authors_field_mixing_a_linked_and_a_bare_name() -> None:
    header = parse_header(
        _synthetic_header(
            "**Implemented (Swift 5.0)**",
            authors_line="[Jane Doe](https://github.com/janedoe), John Smith",
        )
    )
    assert [a.name for a in header.authors] == ["Jane Doe", "John Smith"]
    assert header.authors[0].url == "https://github.com/janedoe"
    assert header.authors[1].url is None


@pytest.mark.parametrize(
    ("status_line", "expected_status", "expected_version"),
    [
        ("**Rejected**", "rejected", None),
        ("**Accepted**", "accepted", None),
        ("**Accepted with modifications**", "accepted with modifications", None),
        ("**Returned for revision**", "returned for revision", None),
        ("**Returned for Revision**", "returned for revision", None),
        ("**Expired**", "expired", None),
        ("**Previewing**", "previewing", None),
        (
            "**Implemented with Modifications (Swift 5.0)**",
            "implemented with modifications",
            "5.0",
        ),
        ("**Implemented**", "implemented", None),
    ],
)
def test_status_vocabulary(
    status_line: str, expected_status: str, expected_version: str | None
) -> None:
    header = parse_header(_synthetic_header(status_line))
    assert header.status == expected_status
    assert header.swift_version == expected_version
