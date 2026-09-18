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
    fence = "```swift\n" + ("let x = 1\n" * 300) + "```\n"
    body = "## Detailed design\n\n" + intro + "\n\n" + fence + "\n\nTrailing prose here.\n"

    chunks = chunk_body(body, max_chars=200, overlap=50)

    assert len(chunks) <= 4
    for chunk in chunks:
        assert chunk.text.count("```") % 2 == 0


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


def test_blank_heading_is_never_a_whitespace_only_section_label() -> None:
    body = "##  \nUntitled content.\n\n## Real Heading\n\nReal content.\n"

    sections = split_sections(body)

    headings = [heading for heading, _ in sections]
    assert "Real Heading" in headings
    assert all(heading == "" or heading.strip() for heading in headings)
