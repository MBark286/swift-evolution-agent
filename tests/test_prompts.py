"""Prompt construction: excerpt formatting and message assembly."""

from __future__ import annotations

from agent.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    find_citations,
    format_excerpt,
    is_abstention,
)
from retrieval.dense import ChunkRecord


def _record(
    se_number: int | None,
    section: str,
    text: str,
    title: str | None = "Title",
    status: str | None = None,
    swift_version: str | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename="x.md" if se_number is None else f"{se_number:04d}-x.md",
        title=title,
        section=section,
        chunk_index=0,
        text=text,
        status=status,
        swift_version=swift_version,
    )


def test_format_excerpt_labels_with_se_number_and_section() -> None:
    chunk = _record(296, "Proposed solution", "Async/await lets you write asynchronous code.")

    excerpt = format_excerpt(chunk)

    assert excerpt.startswith('[SE-0296, "Proposed solution"]')
    assert "Async/await lets you write asynchronous code." in excerpt


def test_format_excerpt_falls_back_when_se_number_is_missing() -> None:
    chunk = _record(None, "Introduction", "Some redirect stub text.")

    excerpt = format_excerpt(chunk)

    assert excerpt.startswith("[unknown source]")


def test_format_excerpt_includes_a_context_header_with_title_status_and_version() -> None:
    chunk = _record(
        481,
        "Detailed design",
        "weak let allows a weak reference in a let binding.",
        title="Weak let bindings",
        status="accepted",
        swift_version="6.3",
    )

    excerpt = format_excerpt(chunk)

    assert "SE-0481 — Weak let bindings | accepted | Swift 6.3 | Detailed design" in excerpt


def test_format_excerpt_header_omits_unknown_fields() -> None:
    chunk = _record(1, "Introduction", "Some text.", title=None)

    excerpt = format_excerpt(chunk)

    assert excerpt == '[SE-0001, "Introduction"]\nSE-0001 | Introduction\nSome text.'


def test_build_messages_includes_system_prompt_and_question() -> None:
    chunks = [_record(1, "Introduction", "Keyword argument labels text.")]

    messages = build_messages("What does SE-0001 change?", chunks)

    assert messages[0].role == "system"
    assert messages[0].content == SYSTEM_PROMPT
    assert messages[1].role == "user"
    assert "What does SE-0001 change?" in messages[1].content
    assert '[SE-0001, "Introduction"]' in messages[1].content
    assert "Keyword argument labels text." in messages[1].content


def test_build_messages_with_no_chunks_still_asks_the_question() -> None:
    messages = build_messages("An unanswerable question", [])

    assert "An unanswerable question" in messages[1].content


def test_build_messages_joins_multiple_excerpts() -> None:
    chunks = [
        _record(1, "Introduction", "First excerpt."),
        _record(2, "Motivation", "Second excerpt."),
    ]

    messages = build_messages("q", chunks)

    assert '[SE-0001, "Introduction"]' in messages[1].content
    assert '[SE-0002, "Motivation"]' in messages[1].content
    assert "First excerpt." in messages[1].content
    assert "Second excerpt." in messages[1].content


def test_find_citations_returns_each_citation_with_its_span_in_order() -> None:
    answer = 'Actors isolate state [SE-0306, "Actor isolation"], see [SE-0313, "Motivation"].'

    citations = find_citations(answer)

    assert [(c.se_number, c.section) for c in citations] == [
        (306, "Actor isolation"),
        (313, "Motivation"),
    ]
    assert [answer[c.start : c.end] for c in citations] == [
        '[SE-0306, "Actor isolation"]',
        '[SE-0313, "Motivation"]',
    ]


def test_find_citations_ignores_shapes_the_prompt_did_not_ask_for() -> None:
    answer = 'See SE-0306, [SE-306, "Motivation"], [SE-0306] and [SE-0306, Motivation].'

    assert find_citations(answer) == []


def test_find_citations_reads_a_formatted_excerpt_label_back() -> None:
    """The label format_excerpt shows the model is the shape it is told to cite."""
    label = format_excerpt(_record(296, "Proposed solution", "text")).splitlines()[0]

    [citation] = find_citations(label)

    assert (citation.se_number, citation.section) == (296, "Proposed solution")


def test_is_abstention_finds_i_dont_know_anywhere_in_the_answer() -> None:
    assert is_abstention("I don't know. The excerpts do not say.")
    assert is_abstention("The excerpts cover actors, but I dont know which version.")
    assert not is_abstention('Actors were introduced in Swift 5.5 [SE-0306, "Introduction"].')


def test_a_section_name_with_quotes_in_it_is_still_a_citation() -> None:
    """The label format_excerpt shows the model carries the section verbatim,
    quotes included, so a citation copied from it has to parse."""
    section = 'Future directions > Formalizing "Development-Only" Build Settings'
    label = format_excerpt(_record(480, section, "text")).splitlines()[0]

    [citation] = find_citations(f'As {label} says, and [SE-0306, "Motivation"] too.')[:1]

    assert (citation.se_number, citation.section) == (480, section)
    assert [c.se_number for c in find_citations(f'{label} and [SE-0306, "Motivation"]')] == [
        480,
        306,
    ]
