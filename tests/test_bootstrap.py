"""Bootstrap interval and paired-delta arithmetic - deterministic, no retrieval."""

from __future__ import annotations

import pytest

from eval.bootstrap import align, bootstrap_ci, paired_delta_ci


def test_a_constant_sample_has_no_spread() -> None:
    interval = bootstrap_ci([1.0] * 10, resamples=200)

    assert interval.mean == 1.0
    assert (interval.low, interval.high) == (1.0, 1.0)
    assert interval.n == 10


def test_the_interval_brackets_the_mean_and_widens_on_a_split_sample() -> None:
    interval = bootstrap_ci([0.0, 1.0] * 10, resamples=500)

    assert interval.mean == pytest.approx(0.5)
    assert interval.low < 0.5 < interval.high


def test_a_smaller_sample_gives_a_wider_interval() -> None:
    """The reason every reported number carries n next to it."""
    small = bootstrap_ci([0.0, 1.0] * 5, resamples=500)
    large = bootstrap_ci([0.0, 1.0] * 50, resamples=500)

    assert (large.high - large.low) < (small.high - small.low)


def test_the_same_seed_reproduces_the_interval_exactly() -> None:
    values = [0.0, 0.5, 1.0, 1.0, 0.25]

    assert bootstrap_ci(values, resamples=200, seed=7) == bootstrap_ci(
        values, resamples=200, seed=7
    )
    assert bootstrap_ci(values, resamples=200, seed=7) != bootstrap_ci(
        values, resamples=200, seed=8
    )


def test_an_empty_sample_is_reported_as_empty_not_as_zero_with_confidence() -> None:
    interval = bootstrap_ci([], resamples=10)

    assert interval.n == 0


def test_an_unchanged_configuration_has_a_delta_of_exactly_zero() -> None:
    values = [1.0, 0.0, 0.5, 1.0]

    interval = paired_delta_ci(values, values, resamples=200)

    assert (interval.mean, interval.low, interval.high) == (0.0, 0.0, 0.0)


def test_a_uniform_improvement_has_a_delta_interval_that_excludes_zero() -> None:
    before = [0.0, 0.5, 0.25, 0.0]
    after = [b + 0.5 for b in before]

    interval = paired_delta_ci(after, before, resamples=200)

    assert interval.mean == pytest.approx(0.5)
    assert interval.low > 0.0


def test_a_change_that_helps_one_question_and_hurts_another_is_not_measured() -> None:
    """The case the whole file exists for: a mean delta of zero with a wide
    interval is 'no measured effect', not 'no effect'."""
    before = [1.0, 0.0, 0.5, 0.5]
    after = [0.0, 1.0, 0.5, 0.5]

    interval = paired_delta_ci(after, before, resamples=500)

    assert interval.mean == pytest.approx(0.0)
    assert interval.low < 0.0 < interval.high


def test_pairing_mismatched_runs_raises_instead_of_inventing_a_difference() -> None:
    with pytest.raises(ValueError):
        paired_delta_ci([1.0, 0.0], [1.0], resamples=10)


def test_align_keeps_only_shared_questions_and_lines_them_up() -> None:
    after = [{"question": "a", "recall": 1.0}, {"question": "b", "recall": 0.0}]
    before = [{"question": "b", "recall": 1.0}, {"question": "a", "recall": 0.5}]

    aligned_after, aligned_before = align(after, before)

    assert [r["question"] for r in aligned_after] == ["a", "b"]
    assert [r["question"] for r in aligned_before] == ["a", "b"]


def test_align_drops_a_question_the_baseline_never_measured() -> None:
    after = [{"question": "a"}, {"question": "new"}]
    before = [{"question": "a"}]

    aligned_after, aligned_before = align(after, before)

    assert [r["question"] for r in aligned_after] == ["a"]
    assert len(aligned_before) == 1
