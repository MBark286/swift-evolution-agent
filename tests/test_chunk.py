"""Section splitting and hard-cap chunking, including fence safety."""

from __future__ import annotations

from ingest.chunk import chunk_body, split_sections

BODY = """## Introduction

Intro text.

## Motivation

Motivation text.
"""


def test_split_sections_by_heading() -> None:
    sections = split_sections(BODY)
    assert [heading for heading, _ in sections] == ["Introduction", "Motivation"]


def test_split_sections_keeps_preamble_before_first_heading() -> None:
    body = "Some preamble.\n\n## Introduction\n\nIntro.\n"
    sections = split_sections(body)
    assert sections[0][0] == ""
    assert "preamble" in sections[0][1]


def test_split_sections_on_empty_body_returns_nothing() -> None:
    assert split_sections("") == []


def test_split_sections_builds_a_path_for_nested_subheadings() -> None:
    body = (
        "## Detailed design\n\n"
        "Intro to the section.\n\n"
        "### Atomic Protocols\n\n"
        "Protocol content.\n\n"
        "### WordPair\n\n"
        "WordPair content.\n"
    )

    sections = split_sections(body)

    assert [path for path, _ in sections] == [
        "Detailed design",
        "Detailed design > Atomic Protocols",
        "Detailed design > WordPair",
    ]


def test_split_sections_builds_a_three_level_path() -> None:
    body = "## A\n\n### B\n\n#### C\n\nDeep content.\n"

    sections = split_sections(body)

    assert [path for path, _ in sections] == ["A", "A > B", "A > B > C"]


def test_split_sections_resets_the_path_on_a_new_top_level_heading() -> None:
    body = "## A\n\n### A.1\n\nContent.\n\n## B\n\nB content.\n"

    sections = split_sections(body)

    assert [path for path, _ in sections] == ["A", "A > A.1", "B"]


def test_chunk_body_never_mixes_two_differently_titled_subsections() -> None:
    # Both subsections fit comfortably under the cap combined - the old
    # heading-is-only-'##' chunker would have merged them into one chunk.
    # Measured on the real corpus: 1154 of 9664 chunks did exactly this.
    body = (
        "## Alternatives considered\n\n"
        "### Custom struct\n\n"
        "First alternative, kept short on purpose.\n\n"
        "### New Filter struct\n\n"
        "Second alternative, also short.\n"
    )

    chunks = chunk_body(body, max_chars=1500, overlap=200)

    headings = [c.heading for c in chunks]
    assert headings == [
        "Alternatives considered > Custom struct",
        "Alternatives considered > New Filter struct",
    ]


def test_chunk_body_keeps_short_section_whole() -> None:
    chunks = chunk_body(BODY, max_chars=1000, overlap=50)
    assert len(chunks) == 2
    assert chunks[0].heading == "Introduction"
    assert chunks[0].text == "Intro text."


def test_chunk_body_splits_long_section_with_overlap() -> None:
    paragraph = "word " * 40 + "\n\n"
    long_section = "## Detailed design\n\n" + paragraph * 10
    chunks = chunk_body(long_section, max_chars=300, overlap=50)
    assert len(chunks) > 1
    assert all(chunk.heading == "Detailed design" for chunk in chunks)


def test_chunk_never_splits_inside_a_fenced_code_block() -> None:
    code = "```swift\n" + ("let x = 1\n" * 50) + "```\n"
    body = "## Detailed design\n\nPadding. " * 5 + "\n\n" + code
    chunks = chunk_body(body, max_chars=200, overlap=20)
    for chunk in chunks:
        assert chunk.text.count("```") % 2 == 0


def test_two_fences_in_one_section_never_split_at_production_defaults() -> None:
    prose = "Padding sentence about the design. " * 40
    fence1 = "```swift\n" + ("let a = compute(x, y, z)\n" * 40) + "```\n"
    fence2 = "```swift\n" + ("let b = 2\n" * 5) + "```\n"
    body = "## Detailed design\n\n" + prose + "\n\n" + fence1 + "\n\n" + fence2 + "\n\nTrailing.\n"

    chunks = chunk_body(body, max_chars=1500, overlap=200)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.count("```") % 2 == 0


def test_a_fence_far_longer_than_the_cap_does_not_crawl_one_char_at_a_time() -> None:
    """Regression: a fence much longer than max_chars pinned the safe split point
    at a fixed position while start crept forward 1 char per call (lower_bound + 1),
    emitting dozens of near-duplicate, shrinking chunks instead of jumping past it.
    Found on the real corpus: SE-0166 chunked into 2137 pieces instead of ~60."""
    intro = "Some short intro text."
    # Distinct lines on purpose: with identical filler every piece is a
    # substring of every longer one, which makes the duplication check below
    # vacuous - the thing the original bug actually produced.
    code = "".join(f"let value{i} = {i}\n" for i in range(200))
    fence = "```swift\n" + code + "```\n"
    body = "## Detailed design\n\n" + intro + "\n\n" + fence + "\n\nTrailing prose here.\n"

    chunks = chunk_body(body, max_chars=200, overlap=50)

    # The count is no longer ~1: an oversized fence is now deliberately cut
    # into cap-sized pieces (see _split_oversized_fence). What still must not
    # happen is the bug's actual signature - dozens of near-duplicate chunks,
    # each a shrinking suffix of the last. Hence the arithmetic bound (3kB of
    # fence at a 200-char cap) plus a containment check, not a bare count.
    assert len(chunks) <= 25
    for chunk in chunks:
        assert chunk.text.count("```") % 2 == 0
    for a in chunks:
        for b in chunks:
            if a is not b:
                assert a.text not in b.text


def test_a_fence_far_longer_than_the_cap_is_cut_into_balanced_pieces() -> None:
    # Measured on the real corpus: all 150 chunks over 2048 chars were one
    # fence, the worst 42026 chars (~10k tokens) against a reranker that only
    # scores the first 512 - everything past that was invisible to ranking.
    fence = "```swift\n" + ("let x = 1\n" * 400) + "```\n"
    body = "## Detailed design\n\n" + fence

    chunks = chunk_body(body, max_chars=1500, overlap=200)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.count("```") == 2, "each piece is still a well-formed fence"
        assert chunk.text.startswith("```swift"), "the info string is re-opened"
        assert len(chunk.text) <= 1500


def test_oversized_fence_split_preserves_every_source_line() -> None:
    lines = [f"let value{i} = {i}" for i in range(300)]
    body = "## Detailed design\n\n```swift\n" + "\n".join(lines) + "\n```\n"

    chunks = chunk_body(body, max_chars=1000, overlap=100)

    recovered = []
    for chunk in chunks:
        recovered += [ln for ln in chunk.text.split("\n") if ln not in ("```swift", "```")]
    assert recovered == lines


def test_a_fence_within_the_cap_is_left_alone() -> None:
    fence = "```swift\nlet x = 1\n```"
    body = "## Detailed design\n\n" + fence + "\n"

    chunks = chunk_body(body, max_chars=1500, overlap=200)

    assert [c.text for c in chunks] == [fence]


def test_a_deeper_heading_looking_line_inside_a_fence_is_not_a_section_boundary() -> None:
    body = (
        "## Detailed design\n\n"
        "Some prose.\n\n"
        "```swift\n"
        "### This looks like a heading but is Swift comment-free code\n"
        "let x = 1\n"
        "```\n\n"
        "More prose after.\n"
    )

    sections = split_sections(body)

    assert [path for path, _ in sections] == ["Detailed design"]


def test_heading_looking_line_inside_a_fence_is_not_a_section_boundary() -> None:
    body = (
        "## Section A\n\n"
        "Some prose.\n\n"
        "```\n"
        "## This looks like a heading but is inside a code fence\n"
        "still code\n"
        "```\n\n"
        "More prose after.\n\n"
        "## Section B\n\n"
        "Section B text.\n"
    )

    sections = split_sections(body)

    assert [heading for heading, _ in sections] == ["Section A", "Section B"]
    chunks = chunk_body(body, max_chars=1000, overlap=100)
    for chunk in chunks:
        assert chunk.text.count("```") % 2 == 0


def test_unclosed_fence_in_source_never_crashes() -> None:
    """A real proposal (SE-0496) has two fenced examples sharing one closing fence -
    a typo in the source markdown itself, not something ingest can safely
    disambiguate: with an odd total of ``` markers, no chunking choice can make
    every chunk's count even without fabricating content. The guarantee here is
    weaker than the fence-safety tests above: no crash, and at least one chunk,
    even though the two examples end up merged into one section-less span."""
    body = (
        "## Proposed solution\n\n"
        "- First example:\n"
        "  ```swift\n"
        "  let a = 1\n"
        "- Second example, sharing the only closing fence:\n"
        "  ```swift\n"
        "  let b = 2\n"
        "  ```\n\n"
        "## Alternatives considered\n\n"
        "Some trailing prose.\n"
    )

    chunks = chunk_body(body, max_chars=200, overlap=20)

    assert chunks


def test_table_of_contents_section_is_dropped() -> None:
    body = (
        "## Table of Contents\n\n"
        "* [Introduction](#introduction)\n"
        "* [Motivation](#motivation)\n\n"
        "## Introduction\n\n"
        "Real content here.\n"
    )

    chunks = chunk_body(body, max_chars=1000, overlap=100)

    assert [c.heading for c in chunks] == ["Introduction"]


def test_mailing_list_section_is_dropped() -> None:
    body = (
        "## Mailing List\n\n"
        "- [Original](https://forums.swift.org/t/example/1)\n"
        "- [Revision](https://forums.swift.org/t/example/2)\n\n"
        "## Motivation\n\n"
        "Real motivation text.\n"
    )

    chunks = chunk_body(body, max_chars=1000, overlap=100)

    assert [c.heading for c in chunks] == ["Motivation"]


def test_a_lone_link_chunk_is_dropped_regardless_of_heading() -> None:
    body = (
        "## Swift-evolution thread\n\n"
        "[Pitch](https://forums.swift.org/t/pitch/1)\n\n"
        "## Detailed design\n\n"
        "Real detailed design content that is not just a link.\n"
    )

    chunks = chunk_body(body, max_chars=1000, overlap=100)

    assert [c.heading for c in chunks] == ["Detailed design"]


def test_technical_content_with_an_inline_link_is_kept() -> None:
    body = (
        "## Introduction\n\n"
        "The standard library `Unmanaged<Instance>` struct provides a "
        "type-safe object wrapper that does not participate in ARC, as "
        "described in [the reference](https://example.com/ref). It is "
        "used throughout the standard library for manual memory management "
        "in performance-sensitive code paths.\n"
    )

    chunks = chunk_body(body, max_chars=1000, overlap=100)

    assert len(chunks) == 1
    assert "type-safe object wrapper" in chunks[0].text


def test_blank_heading_is_never_a_whitespace_only_section_label() -> None:
    body = "##  \nUntitled content.\n\n## Real Heading\n\nReal content.\n"

    sections = split_sections(body)

    headings = [heading for heading, _ in sections]
    assert "Real Heading" in headings
    assert all(heading == "" or heading.strip() for heading in headings)
