"""Header parsing against fixtures that reproduce real formatting quirks."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingest.headers import parse_header, se_number_from_filename
from ingest.proposal import parse_proposal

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


def _header(*fields: str, after: str = "") -> str:
    return "# Title\n\n" + "\n".join(fields) + "\n\n## Introduction\n\nBody.\n" + after


def test_two_linked_authors_with_no_comma_between_them_are_both_kept() -> None:
    """SE-0342 writes its two authors with no comma, and the second was lost."""
    header = parse_header(
        _header(
            "* Authors: [neonichu](https://github.com/neonichu) [tomerd](https://github.com/tomerd)"
        )
    )

    assert [(a.name, a.url) for a in header.authors] == [
        ("neonichu", "https://github.com/neonichu"),
        ("tomerd", "https://github.com/tomerd"),
    ]


def test_reference_style_links_resolve_against_definitions_anywhere_in_the_file() -> None:
    """SE-0155 names its people as [Name][] and defines the links at the bottom."""
    header = parse_header(
        _header(
            "* Authors: [Daniel Duan][], [Joe Groff][]",
            "* Review Manager: [John McCall][]",
            "* Previous Revision: [1][Revision 1]",
            after=(
                "\n[Daniel Duan]: https://github.com/dduan\n"
                "[Joe Groff]: https://github.com/jckarter\n"
                "[John McCall]: https://github.com/rjmccall\n"
                "[Revision 1]: https://github.com/swiftlang/swift-evolution/blob/abc/proposals/0155-x.md\n"
            ),
        )
    )

    assert [(a.name, a.url) for a in header.authors] == [
        ("Daniel Duan", "https://github.com/dduan"),
        ("Joe Groff", "https://github.com/jckarter"),
    ]
    assert [(m.name, m.url) for m in header.review_managers] == [
        ("John McCall", "https://github.com/rjmccall")
    ]
    assert header.revision_links == [
        "https://github.com/swiftlang/swift-evolution/blob/abc/proposals/0155-x.md"
    ]


def test_author_text_that_names_no_one_is_a_note_not_an_author() -> None:
    """SE-0217 ends its author list with "and several other folk"."""
    header = parse_header(
        _header("* Authors: [Ben Cohen](https://github.com/airspeedswift), and several other folk")
    )

    assert [a.name for a in header.authors] == ["Ben Cohen"]
    assert header.author_notes == ["and several other folk"]


def test_every_review_manager_is_kept() -> None:
    """SE-0240, SE-0368, SE-0427 and SE-0480 each have two."""
    header = parse_header(
        _header(
            "* Review Manager: [Doug Gregor](https://github.com/DougGregor), "
            "[Ben Cohen](https://github.com/AirspeedSwift)"
        )
    )

    assert [m.name for m in header.review_managers] == ["Doug Gregor", "Ben Cohen"]
    assert header.review_manager is not None and header.review_manager.name == "Doug Gregor"


@pytest.mark.parametrize("placeholder", ["TBD", "N/A"])
def test_a_placeholder_review_manager_is_no_review_manager(placeholder: str) -> None:
    """SE-0079, SE-0100 and SE-0177 say TBD; SE-0051 says N/A."""
    header = parse_header(_header(f"* Review Manager: {placeholder}"))

    assert header.review_managers == []
    assert header.review_manager_raw == placeholder


def test_a_bullet_ends_the_field_above_it() -> None:
    """SE-0190 has a bare bullet after its Status, which was read as part of it."""
    header = parse_header(
        _header(
            "* Status: **Implemented (Swift 4.1)**",
            "* [Swift Evolution Review Thread](https://forums.swift.org/t/review-se-0190/7082)",
        )
    )

    assert header.status_raw == "Implemented (Swift 4.1)"
    assert header.swift_version == "4.1"


def test_a_field_the_parser_does_not_read_still_ends_the_field_above_it() -> None:
    """SE-0106's Bugs field wraps onto an indented line after its Status."""
    header = parse_header(
        _header(
            "* Status: **Implemented (Swift 3.0)**",
            "* Bugs: [SR-1823](https://bugs.swift.org/browse/SR-1823),",
            "        [SR-1887](https://bugs.swift.org/browse/SR-1887)",
        )
    )

    assert header.status_raw == "Implemented (Swift 3.0)"
    assert header.swift_version == "3.0"


def test_fields_inside_an_html_comment_are_not_read() -> None:
    """SE-0426 keeps the template's field list in a comment, with fields that
    would otherwise be read: a review manager and a previous proposal."""
    header = parse_header(
        _header(
            "* Status: **Implemented (Swift 6.0)**",
            "<!--",
            "* Previous Proposal: [SE-0001](0001-x.md)",
            "* Review Manager: [Someone](https://github.com/someone)",
            "-->",
        )
    )

    assert header.relations == []
    assert header.review_manager_raw is None


def test_relation_fields_in_every_spelling_become_relations() -> None:
    header = parse_header(
        _header(
            "* Proposal: [SE-0412](0412-x.md)",
            "* Previous Proposals: [SE-0302](0302-a.md), [SE-0306](0306-actors.md)",
            "* Previous Proposal: [SE-0466: Control default actor isolation inference][SE-0466]",
            "* Superseding Proposal: [SE-0498: Runtime demangle](https://github.com/swiftlang/"
            "swift-evolution/blob/main/proposals/0498-runtime-demangle.md)",
            "* Superseded by: [SE-0258](0258-property-wrappers.md)",
            "* Next Proposal: [SE-0245](0245-array-uninitialized-initializer.md)",
            "* Related Proposals:",
            "   - [SE-0023] API Design Guidelines",
            "   - [SE-0412](0412-x.md) this proposal itself",
            after="\n[SE-0023]: https://github.com/swiftlang/swift-evolution/blob/main/proposals/0023-api.md\n",
        ),
        412,
    )

    assert [(r.kind, r.se_number) for r in header.relations] == [
        ("previous", 302),
        ("previous", 306),
        ("previous", 466),
        ("superseded_by", 498),
        ("superseded_by", 258),
        ("next", 245),
        ("related", 23),
    ]


def test_a_relation_is_read_from_the_file_name_when_the_link_text_has_no_number() -> None:
    header = parse_header(
        _header("* Previous Proposal: [the earlier one](0237-contiguous-collection.md)")
    )

    assert [(r.kind, r.se_number) for r in header.relations] == [("previous", 237)]


def test_revision_links_are_github_revisions_of_the_text_and_nothing_else() -> None:
    repo = "https://github.com/swiftlang/swift-evolution"
    header = parse_header(
        _header(
            "* Revision: 2",
            f"* Previous Revisions: [[1]]({repo}/blob/a/0253.md), [2](h{repo}/blob/b/0253.md)",
            f"* Previous versions: [Revision #2]({repo}/commit/c), "
            "[Returned for revision](https://forums.swift.org/t/se-0282/35382/69), "
            "[0](https://gist.github.com/someone/d1ed)",
            f"* Prior revisions: [Version 1]({repo}/commit/e)",
            f"* [Previous Revision #1]({repo}/commit/d#diff-e)",
        )
    )

    assert header.revision_links == [
        f"{repo}/blob/a/0253.md",
        f"{repo}/blob/b/0253.md",
        f"{repo}/commit/c",
        f"{repo}/commit/e",
        f"{repo}/commit/d#diff-e",
    ]


def test_the_swift_version_is_read_from_the_status_and_never_from_another_field() -> None:
    """SE-0410 carries a document date in a Version field."""
    header = parse_header(_header("* Status: **Accepted**", "* Version: 2023-12-04"))

    assert header.swift_version is None


def test_a_proposal_parsed_from_its_file_does_not_relate_to_itself() -> None:
    proposal = parse_proposal(
        "0412-x.md",
        _header("* Related Proposals: [SE-0412](0412-x.md), [SE-0302](0302-a.md)"),
    )

    assert [(r.kind, r.se_number) for r in proposal.header.relations] == [("related", 302)]


def test_a_revision_link_that_is_not_an_earlier_text_is_dropped() -> None:
    """SE-0519 keeps the template's placeholder outside any comment; SE-0305
    links to its own file on main; SE-0386's file name really is NNNN-..."""
    repo = "https://github.com/swiftlang/swift-evolution"
    header = parse_header(
        _header(
            f"* Previous Revision: *if applicable* [1]({repo}/blob/...commit-ID.../proposals/"
            "NNNN-filename.md)",
            f"* Previous Revisions: [1]({repo}/blob/main/proposals/0305-x.md), "
            f"[2]({repo}/blob/2d5a/proposals/NNNN-package-access-modifier.md)",
        )
    )

    assert header.revision_links == [f"{repo}/blob/2d5a/proposals/NNNN-package-access-modifier.md"]


def test_a_label_line_with_bullets_under_it_is_read_as_a_field() -> None:
    """SE-0437 and SE-0465 write "Related proposals:" on a line of its own,
    SE-0086 and SE-0395 a heading, and SE-0077 a bold "Revision history"; the
    bullets under each are its values. A table of contents under any other
    label is not."""
    repo = "https://github.com/swiftlang/swift-evolution"
    header = parse_header(
        _header(
            "* Status: **Implemented (Swift 6.0)**",
            "",
            "<small>",
            "",
            "Related proposals:",
            "",
            "- [SE-0377] `borrowing` and `consuming` parameter ownership modifiers",
            "- [SE-0390] Noncopyable structs and enums",
            "",
            "</small>",
            "",
            "[SE-0377]: https://github.com/swiftlang/swift-evolution/blob/main/proposals/0377-a.md",
            "[SE-0390]: https://github.com/swiftlang/swift-evolution/blob/main/proposals/0390-b.md",
            "",
            "##### Related radars or Swift bugs",
            "",
            "* [SE-0069](0069-swift-mutability-for-foundation.md): Swift Mutability for Foundation",
            "",
            "#### Suggested Reading",
            "",
            "* [Expression Macros](https://github.com/swiftlang/swift-evolution/blob/main/"
            "proposals/0382-expression-macros.md)",
            "",
            "**Revision history**",
            "",
            f"- **[v1]({repo}/blob/40c2/proposals/0077-operator-precedence.md)** Initial version",
            "- **v2** After the first review",
            "",
            "### Table of Contents",
            "",
            "  * [Motivation](#motivation)",
            "* [SE-0001](0001-x.md) listed under a label that is not read",
        )
    )

    assert [(r.kind, r.se_number) for r in header.relations] == [
        ("related", 377),
        ("related", 390),
        ("related", 69),
        ("related", 382),
    ]
    assert header.revision_links == [f"{repo}/blob/40c2/proposals/0077-operator-precedence.md"]
