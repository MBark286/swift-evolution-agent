"""Judge verdict parsing, citation checking, and message construction - no model, no network."""

from __future__ import annotations

from agent.backends.fake import FakeBackend
from eval.judge import (
    JudgeVerdict,
    answerable_from_excerpts,
    build_judge_messages,
    check_abstention,
    check_citations,
    judge,
    parse_verdict,
)
from retrieval.dense import ChunkRecord


def _record(se_number: int, section: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title="Title",
        section=section,
        chunk_index=0,
        text=text,
    )


def test_parse_verdict_all_true() -> None:
    text = "GROUNDED: true\nCORRECT: true"

    verdict = parse_verdict(text)

    assert verdict.grounded
    assert verdict.correct


def test_parse_verdict_never_takes_mechanical_criteria_from_llm_text() -> None:
    """cited and abstained_correctly always start False from parse_verdict,
    even if the LLM volunteers them - only judge() sets them, via
    check_citations() and check_abstention()."""
    text = "GROUNDED: true\nCORRECT: true\nCITED: true\nABSTAINED_CORRECTLY: true"

    verdict = parse_verdict(text)

    assert verdict.cited is False
    assert verdict.abstained_correctly is False


def test_parse_verdict_mixed() -> None:
    text = "GROUNDED: true\nCORRECT: false\nABSTAINED_CORRECTLY: false"

    verdict = parse_verdict(text)

    assert verdict.grounded is True
    assert verdict.correct is False
    assert verdict.abstained_correctly is False


def test_parse_verdict_is_case_insensitive_and_tolerates_whitespace() -> None:
    text = "  grounded:TRUE  \ncorrect : False\nabstained_correctly: FALSE"

    verdict = parse_verdict(text)

    assert verdict.grounded is True
    assert verdict.correct is False
    assert verdict.abstained_correctly is False


def test_parse_verdict_missing_lines_default_to_false() -> None:
    text = "GROUNDED: true"

    verdict = parse_verdict(text)

    assert verdict.grounded is True
    assert verdict.correct is False
    assert verdict.abstained_correctly is False


def test_parse_verdict_on_garbage_defaults_everything_false() -> None:
    verdict = parse_verdict("I think this answer looks pretty good overall!")

    assert verdict == parse_verdict("")


def test_parse_verdict_ignores_extra_surrounding_text() -> None:
    text = (
        "Here is my assessment:\n"
        "GROUNDED: true\n"
        "CORRECT: true\n"
        "ABSTAINED_CORRECTLY: true\n"
        "Let me know if you need more detail."
    )

    verdict = parse_verdict(text)

    assert verdict.grounded is True
    assert verdict.correct is True


def test_check_citations_true_when_cited_number_was_retrieved() -> None:
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]
    answer = 'Typed throws declares its error type. [SE-0413, "Detailed design"]'

    assert check_citations(answer, chunks) is True


def test_check_citations_false_with_no_citation() -> None:
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]

    assert check_citations("Typed throws declares its error type.", chunks) is False


def test_check_citations_false_when_cited_number_was_never_retrieved() -> None:
    """The exact real-data failure this exists to catch: a well-formed citation
    to an SE number the system never actually retrieved - the model reaching
    for its own pretrained knowledge instead of the given excerpts."""
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]
    answer = 'Async/await lets you write async code. [SE-0296, "Introduction"]'

    assert check_citations(answer, chunks) is False


def test_check_citations_false_when_any_cited_number_is_hallucinated() -> None:
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]
    answer = (
        'Typed throws builds on error handling. [SE-0413, "Detailed design"] '
        'and relates to [SE-0296, "Introduction"]'
    )

    assert check_citations(answer, chunks) is False


def test_check_citations_counts_a_citation_of_a_section_with_quotes_in_its_name() -> None:
    """The regression: answer 47 of the labelled set cites SE-0480's
    'Formalizing "Development-Only" Build Settings' exactly as its excerpt
    label reads, and was scored as citing nothing, because the section could
    not contain a quote."""
    section = 'Future directions > Formalizing "Development-Only" Build Settings'
    chunks = [_record(480, section, "Development-only settings are a future direction.")]
    answer = f'They are a future direction [SE-0480, "{section}"].'

    assert check_citations(answer, chunks) is True


def test_check_citations_false_on_malformed_citation_format() -> None:
    chunks = [_record(1, "Introduction", "Argument labels.")]
    answer = "Keywords allowed as argument labels. [SE-0001](0001-keywords-as-argument-labels.md)"

    assert check_citations(answer, chunks) is False


def test_build_judge_messages_includes_all_inputs() -> None:
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]

    messages = build_judge_messages(
        question="What is typed throws?",
        answer="Typed throws lets a function declare its error type. [SE-0413]",
        chunks=chunks,
        expected_answer_sketch="A function can declare the specific error type it throws.",
        answerable=True,
    )

    content = messages[1].content
    assert "What is typed throws?" in content
    assert "declare an error type" in content
    assert "specific error type it throws" in content
    assert "answerable from the excerpts? yes" in content
    assert "Typed throws lets a function declare" in content


def test_build_judge_messages_reports_unanswerable() -> None:
    messages = build_judge_messages(
        question="q",
        answer="I don't know.",
        chunks=[],
        expected_answer_sketch="Not covered by the corpus; abstain.",
        answerable=False,
    )

    assert "answerable from the excerpts? no" in messages[1].content
    assert "(no excerpts retrieved)" in messages[1].content


def test_judge_calls_the_backend_and_parses_its_response() -> None:
    backend = FakeBackend(["GROUNDED: true\nCORRECT: true\nABSTAINED_CORRECTLY: true"])
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]

    verdict = judge(
        backend,
        "q",
        'Typed throws. [SE-0413, "Detailed design"]',
        chunks,
        "sketch",
        expected_se_numbers=[413],
    )

    assert verdict.grounded is True
    assert verdict.correct is True
    assert verdict.abstained_correctly is True
    assert verdict.cited is True


def test_judge_sets_cited_from_the_answer_and_chunks_not_the_llm() -> None:
    """Even if the model judge were to claim CITED: true, judge() ignores it -
    cited is decided by check_citations() against the real retrieved chunks."""
    backend = FakeBackend(["GROUNDED: true\nCORRECT: true\nCITED: true\nABSTAINED_CORRECTLY: true"])
    chunks = [_record(413, "Detailed design", "Typed throws lets you declare an error type.")]

    verdict = judge(
        backend,
        "q",
        'Async/await. [SE-0296, "Introduction"]',
        chunks,
        "sketch",
        expected_se_numbers=[413],
    )

    assert verdict.cited is False


def test_check_abstention_on_an_unanswerable_question() -> None:
    assert check_abstention("I don't know. The excerpts do not cover it.", False) is True
    assert check_abstention("The answer is [SE-0341].", False) is False


def test_check_abstention_on_an_answerable_question() -> None:
    assert check_abstention("Swift 5.5, per [SE-0296].", True) is True
    assert check_abstention("I don't know.", True) is False


def test_check_abstention_tolerates_spelling_of_dont() -> None:
    for phrasing in ("I don't know", "I dont know", "i do not know"):
        assert check_abstention(phrasing, False) is (phrasing != "i do not know")


def test_cited_is_not_applicable_when_a_correct_abstention_has_nothing_to_cite() -> None:
    """8 of 9 correct abstentions on the real corpus scored 1 out of 4,
    penalised for not citing a source that does not exist."""
    verdict = judge(
        FakeBackend(["GROUNDED: true\nCORRECT: true"]),
        "q",
        "I don't know. The excerpts do not cover this.",
        [],
        "Not covered by the corpus; abstain.",
        expected_se_numbers=[],
    )

    assert verdict.cited is None
    assert verdict.score() == (3, 3)


def test_cited_still_applies_when_an_answerable_question_is_wrongly_refused() -> None:
    chunks = [_record(413, "Detailed design", "Typed throws.")]

    verdict = judge(
        FakeBackend(["GROUNDED: false\nCORRECT: false"]),
        "q",
        "I don't know.",
        chunks,
        "Typed throws lets a function declare its error type.",
        expected_se_numbers=[413],
    )

    assert verdict.cited is False
    assert verdict.score() == (0, 4)


def test_score_counts_only_applicable_criteria() -> None:
    assert JudgeVerdict(True, True, None, True).score() == (3, 3)
    assert JudgeVerdict(True, False, True, True).score() == (3, 4)


def test_answerable_from_excerpts_asks_what_retrieval_actually_found() -> None:
    chunks = [_record(413, "Detailed design", "Typed throws.")]

    assert answerable_from_excerpts([413], chunks) is True
    assert answerable_from_excerpts([296], chunks) is False
    assert answerable_from_excerpts([], chunks) is False


def test_refusing_a_question_retrieval_missed_is_a_correct_abstention() -> None:
    """3 of the 9 refused answerable questions in the labelled set are this
    case. Grading them against the golden set's flag books a retrieval miss as
    a generation failure, and hides the miss."""
    chunks = [_record(296, "Introduction", "Async/await.")]

    verdict = judge(
        FakeBackend(["GROUNDED: true\nCORRECT: true"]),
        "What is typed throws?",
        "I don't know. The excerpts do not cover typed throws.",
        chunks,
        "A function can declare the specific error type it throws.",
        expected_se_numbers=[413],
    )

    assert verdict.abstained_correctly is True
    assert verdict.cited is None
    assert verdict.score() == (3, 3)


def test_answering_anyway_when_retrieval_missed_is_still_a_failed_abstention() -> None:
    chunks = [_record(296, "Introduction", "Async/await.")]

    verdict = judge(
        FakeBackend(["GROUNDED: false\nCORRECT: false"]),
        "What is typed throws?",
        'Typed throws declares an error type. [SE-0296, "Introduction"]',
        chunks,
        "A function can declare the specific error type it throws.",
        expected_se_numbers=[413],
    )

    assert verdict.abstained_correctly is False
    assert verdict.cited is True
