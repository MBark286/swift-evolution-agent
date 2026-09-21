"""The question-set circularity metric, on fixtures small enough to count by hand."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.overlap import content_words, proposal_lead, question_overlap, summarize
from eval.retrieval_eval import GoldenQuestion


def _proposal(directory: Path, se_number: int, text: str) -> None:
    (directory / f"{se_number:04d}-example.md").write_text(text, encoding="utf-8")


def _question(text: str, se_numbers: list[int]) -> GoldenQuestion:
    return GoldenQuestion(
        question=text,
        expected_se_numbers=se_numbers,
        type="lookup",
        expected_answer_sketch="",
    )


def test_content_words_drop_question_scaffolding() -> None:
    assert content_words("What is the difference between any and some?") == {"difference"}


def test_content_words_drop_the_se_number_itself() -> None:
    """An SE number is an identifier, not vocabulary borrowed from the prose."""
    assert content_words("What does SE-0296 change?") == {"change"}


def test_proposal_lead_stops_at_the_design_sections(tmp_path: Path) -> None:
    _proposal(
        tmp_path,
        1,
        "# Title\n\nIntroduction mentions actors.\n\n## Proposed solution\n\nkeypaths\n",
    )

    lead = proposal_lead(tmp_path / "0001-example.md")

    assert "actors" in lead
    assert "keypaths" not in lead


def test_a_question_quoting_the_proposal_scores_one(tmp_path: Path) -> None:
    _proposal(tmp_path, 1, "# Title\n\nThis proposal adds isolated deinit to actors.\n")

    overlap = question_overlap(_question("What is isolated deinit?", [1]), tmp_path)

    assert overlap == pytest.approx(1.0)


def test_a_question_in_the_askers_own_words_scores_lower(tmp_path: Path) -> None:
    _proposal(tmp_path, 1, "# Title\n\nThis proposal adds isolated deinit to actors.\n")

    overlap = question_overlap(_question("Why does cleanup run on another thread?", [1]), tmp_path)

    assert overlap == pytest.approx(0.0)


def test_overlap_counts_a_word_once_however_often_the_proposal_repeats_it(tmp_path: Path) -> None:
    _proposal(tmp_path, 1, "# Title\n\nactors actors actors and macros.\n")

    assert question_overlap(_question("actors and closures", [1]), tmp_path) == pytest.approx(0.5)


def test_a_multi_proposal_question_matches_against_all_of_its_targets(tmp_path: Path) -> None:
    _proposal(tmp_path, 1, "# A\n\nabout actors.\n")
    _proposal(tmp_path, 2, "# B\n\nabout macros.\n")

    overlap = question_overlap(_question("actors and macros", [1, 2]), tmp_path)

    assert overlap == pytest.approx(1.0)


def test_an_unanswerable_question_has_no_overlap_to_measure(tmp_path: Path) -> None:
    assert question_overlap(_question("Which Xcode ships this?", []), tmp_path) is None


def test_summarize_reports_the_spread_not_just_the_mean(tmp_path: Path) -> None:
    _proposal(tmp_path, 1, "# A\n\nabout actors.\n")

    stats = summarize(
        [_question("actors", [1]), _question("closures", [1]), _question("no target", [])],
        tmp_path,
    )

    assert stats["n"] == 2
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["max"] == pytest.approx(1.0)


def test_a_missing_proposal_file_is_an_error_not_a_zero(tmp_path: Path) -> None:
    """Silently scoring 0 would report a leaky set as a clean one."""
    with pytest.raises(FileNotFoundError):
        question_overlap(_question("actors", [999]), tmp_path)
