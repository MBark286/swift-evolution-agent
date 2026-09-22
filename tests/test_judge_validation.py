"""TPR/TNR arithmetic, and the integrity of the committed label files."""

from __future__ import annotations

from agent.backends.fake import FakeBackend
from eval.judge_validation import (
    CRITERIA,
    load_labelled_answers,
    load_reference,
    mechanical_verdicts,
    rates,
    rerun_verdicts,
    stale_abstention_labels,
)


def test_rates_separates_agreement_on_true_from_agreement_on_false() -> None:
    reference = {(1, "grounded"): True, (2, "grounded"): True, (3, "grounded"): False}
    verdicts = {
        1: {"grounded": True},  # true positive
        2: {"grounded": False},  # false negative
        3: {"grounded": True},  # false positive
    }

    result = rates(verdicts, reference, "grounded")

    assert (result.tpr, result.tnr) == (0.5, 0.0)


def test_a_judge_that_always_says_true_scores_a_perfect_tpr_and_a_zero_tnr() -> None:
    """The failure mode this whole module exists to expose: a criterion that is
    always true looks excellent on accuracy and carries no information."""
    reference = {(i, "correct"): i < 8 for i in range(10)}
    verdicts = {i: {"correct": True} for i in range(10)}

    result = rates(verdicts, reference, "correct")

    assert result.tpr == 1.0
    assert result.tnr == 0.0


def test_rates_ignores_criteria_and_answers_the_reference_does_not_cover() -> None:
    reference = {(1, "grounded"): True, (1, "correct"): False}
    verdicts = {1: {"grounded": True, "correct": False}, 99: {"grounded": False, "correct": False}}

    result = rates(verdicts, reference, "grounded")

    assert (result.true_positives, result.false_negatives) == (1, 0)
    assert (result.true_negatives, result.false_positives) == (0, 0)


def test_a_criterion_with_no_negative_examples_reports_no_tnr_rather_than_zero() -> None:
    result = rates({1: {"grounded": True}}, {(1, "grounded"): True}, "grounded")

    assert result.tpr == 1.0
    assert result.tnr is None


def test_the_committed_labelled_answers_are_complete() -> None:
    answers = load_labelled_answers()

    assert len(answers) == 71
    assert {len(a.chunks) for a in answers} == {5}
    assert all(a.answer and a.question for a in answers)
    assert all(set(a.recorded_verdict) >= {"grounded", "correct"} for a in answers)


def test_every_reference_judgment_points_at_a_labelled_answer() -> None:
    answers = {a.answer_id for a in load_labelled_answers()}
    reference = load_reference()

    assert len(reference) == 213
    assert {criterion for _, criterion in reference} == set(CRITERIA)
    assert {answer_id for answer_id, _ in reference} <= answers


def test_the_mechanical_abstention_rule_matches_the_reference_exactly() -> None:
    """The measurement that took ABSTAINED_CORRECTLY away from the model: the
    rule agrees with every hand-checked label, where the model judge never
    once recognised a wrong abstention."""
    result = rates(
        mechanical_verdicts(load_labelled_answers()), load_reference(), "abstained_correctly"
    )

    assert result.tpr == 1.0
    assert result.tnr == 1.0


def test_rerun_passes_the_golden_proposals_to_the_judge_not_a_bare_flag() -> None:
    """judge() decides abstention from what the excerpts contain, so it takes
    the expected SE numbers. Handing it is_answerable instead raises, and it
    did: this loop and that signature arrived on separate branches, and nothing
    exercised the two of them together until a real judging run."""
    answers = load_labelled_answers()[:2]

    verdicts = rerun_verdicts(
        answers, FakeBackend(["GROUNDED: true\nCORRECT: true"]), progress=False
    )

    assert set(verdicts) == {a.answer_id for a in answers}
    assert all(set(v) == {"grounded", "correct", "abstained_correctly"} for v in verdicts.values())


def test_rerun_verdicts_reads_the_judge_not_the_recorded_values() -> None:
    answer = load_labelled_answers()[0]

    verdicts = rerun_verdicts(
        [answer], FakeBackend(["GROUNDED: false\nCORRECT: false"]), progress=False
    )

    assert verdicts[answer.answer_id]["grounded"] is False
    assert verdicts[answer.answer_id]["correct"] is False


def test_stale_abstention_labels_names_the_answers_the_rule_change_moved() -> None:
    """abstained_correctly used to ask whether the corpus can answer, and now
    asks whether the excerpts could. The two differ exactly where retrieval
    missed, and the committed labels predate the change."""
    stale = stale_abstention_labels(load_labelled_answers())

    assert stale, "the labelled set contains retrieval misses, so some labels must be stale"
    answers = {a.answer_id: a for a in load_labelled_answers()}
    for answer_id in stale:
        answer = answers[answer_id]
        retrieved = {c.se_number for c in answer.chunks}
        assert answer.is_answerable
        assert not (set(answer.expected_se_numbers) & retrieved)
