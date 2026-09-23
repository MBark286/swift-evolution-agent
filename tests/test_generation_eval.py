"""The three buckets a generation score has to be split into - no model, no retrieval."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

import agent.backends
import eval.generation_eval as generation_eval
from agent.backends.fake import FakeBackend
from eval.generation_eval import (
    BUCKETS,
    ScoredAnswer,
    baseline_rows,
    compare,
    score_answers,
    to_rows,
)
from eval.judge import JudgeVerdict
from eval.retrieval_eval import GoldenQuestion
from retrieval.dense import ChunkRecord, SearchResult


class ScriptedRetriever:
    """Returns the chunks it was told to, per question."""

    def __init__(self, by_question: dict[str, list[ChunkRecord]]) -> None:
        self._by_question = by_question

    def search(self, query: str, k: int) -> Sequence[SearchResult]:
        return [SearchResult(chunk=c, score=1.0) for c in self._by_question.get(query, [])][:k]


def _record(se_number: int) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title="Title",
        section="Introduction",
        chunk_index=0,
        text=f"Text of SE-{se_number:04d}.",
    )


def _question(text: str, se_numbers: list[int]) -> GoldenQuestion:
    return GoldenQuestion(
        question=text,
        expected_se_numbers=se_numbers,
        type="lookup" if se_numbers else "unanswerable",
        expected_answer_sketch="sketch",
    )


def _scored(question: GoldenQuestion, answerable: bool, verdict: JudgeVerdict) -> ScoredAnswer:
    return ScoredAnswer(
        question=question,
        answer="a",
        retrieved_se_numbers=[1],
        answerable=answerable,
        verdict=verdict,
    )


def test_an_answer_whose_proposal_was_retrieved_is_the_only_one_measuring_generation() -> None:
    scored = _scored(_question("q", [413]), True, JudgeVerdict(True, True, True, True))

    assert scored.bucket == "retrieved"


def test_a_question_whose_proposal_retrieval_missed_is_its_own_bucket() -> None:
    """Counting this as a generation failure books a retrieval miss twice and
    hides it once."""
    scored = _scored(_question("q", [413]), False, JudgeVerdict(True, False, None, True))

    assert scored.bucket == "missed"


def test_a_question_the_corpus_cannot_answer_is_never_a_retrieval_miss() -> None:
    scored = _scored(_question("q", []), False, JudgeVerdict(True, True, None, True))

    assert scored.bucket == "unanswerable"


def test_score_answers_puts_each_question_in_the_right_bucket() -> None:
    hit, miss, unanswerable = (
        _question("hit", [413]),
        _question("miss", [413]),
        _question("none", []),
    )
    retriever = ScriptedRetriever(
        {"hit": [_record(413)], "miss": [_record(296)], "none": [_record(296)]}
    )
    # two calls per question: one to answer, one to judge.
    backend = FakeBackend(["I don't know.", "GROUNDED: true\nCORRECT: true"] * 3)

    scored = score_answers(retriever, backend, [hit, miss, unanswerable], progress=False)

    assert [a.bucket for a in scored] == ["retrieved", "missed", "unanswerable"]


def test_refusing_is_scored_correct_in_the_missed_bucket_and_wrong_when_retrieved() -> None:
    hit, miss = _question("hit", [413]), _question("miss", [413])
    retriever = ScriptedRetriever({"hit": [_record(413)], "miss": [_record(296)]})
    backend = FakeBackend(["I don't know.", "GROUNDED: true\nCORRECT: true"] * 2)

    scored = score_answers(retriever, backend, [hit, miss], progress=False)

    assert scored[0].verdict.abstained_correctly is False
    assert scored[1].verdict.abstained_correctly is True
    # nothing to cite when the excerpts could not answer, so cited does not apply
    assert scored[0].verdict.cited is False
    assert scored[1].verdict.cited is None


def test_to_rows_records_what_was_expected_and_what_was_retrieved() -> None:
    scored = _scored(_question("q", [413]), True, JudgeVerdict(True, True, True, True))

    row = to_rows([scored])[0]

    assert row["bucket"] == "retrieved"
    assert row["expected_se_numbers"] == [413]
    assert row["retrieved_se_numbers"] == [1]
    assert row["verdict"]["grounded"] is True


def test_the_buckets_are_exhaustive() -> None:
    questions = [_question("q", [1]), _question("q", [1]), _question("q", [])]
    verdict = JudgeVerdict(True, True, True, True)
    buckets = {
        _scored(questions[0], True, verdict).bucket,
        _scored(questions[1], False, verdict).bucket,
        _scored(questions[2], False, verdict).bucket,
    }

    assert buckets == set(BUCKETS)


def test_the_judge_backend_can_be_pinned_while_the_answering_model_changes() -> None:
    """With one backend doing both, swapping the answering model silently swaps
    the judge, and a comparison of two runs measures two changes at once."""
    question = _question("hit", [413])
    retriever = ScriptedRetriever({"hit": [_record(413)]})
    answering = FakeBackend(['Typed throws. [SE-0413, "Introduction"]'])
    judging = FakeBackend(["GROUNDED: false\nCORRECT: false"])

    scored = score_answers(retriever, answering, [question], progress=False, judge_backend=judging)

    assert scored[0].answer.startswith("Typed throws.")
    assert scored[0].verdict.grounded is False
    assert scored[0].verdict.correct is False


def test_one_backend_still_does_both_when_no_judge_is_given() -> None:
    question = _question("hit", [413])
    retriever = ScriptedRetriever({"hit": [_record(413)]})
    backend = FakeBackend(["I don't know.", "GROUNDED: true\nCORRECT: true"])

    scored = score_answers(retriever, backend, [question], progress=False)

    assert scored[0].answer == "I don't know."
    assert scored[0].verdict.grounded is True


def _row(question: str, answer: str, **verdict: bool | None) -> dict[str, object]:
    criteria = {"grounded": True, "correct": True, "cited": True, "abstained_correctly": True}
    return {"question": question, "answer": answer, "verdict": {**criteria, **verdict}}


def test_a_run_compared_with_itself_has_every_answer_identical() -> None:
    rows = [_row("q1", "a"), _row("q2", "b", cited=None)]

    lines = compare(rows, rows)

    assert lines[:2] == [
        "=== against the baseline (2 shared questions) ===",
        "identical answers: 2 of 2",
    ]
    assert not any("changed" in line for line in lines)


def test_a_changed_answer_is_named_and_each_criterion_counts_both_directions() -> None:
    before = [
        _row("same", "a"),
        _row("better", "b", correct=False),
        _row("worse", "c"),
        _row("now applies", "d", cited=None),
        _row("no longer applies", "e"),
    ]
    after = [
        _row("same", "a"),
        _row("better", "b2"),
        _row("worse", "c2", correct=False, grounded=False),
        _row("now applies", "d2"),
        _row("no longer applies", "e2", cited=None),
    ]

    lines = compare(after, before)

    assert lines[1] == "identical answers: 1 of 5"
    assert [line for line in lines if "changed:" in line] == [
        "  changed: better",
        "  changed: worse",
        "  changed: now applies",
        "  changed: no longer applies",
    ]
    assert "  grounded               passed only after: 0, only before: 1" in lines
    assert "  correct                passed only after: 1, only before: 1" in lines
    cited = "  cited                  passed only after: 0, only before: 0"
    assert f"{cited}, 2 changed whether it applies" in lines


def test_questions_in_only_one_run_are_counted_not_paired() -> None:
    lines = compare([_row("q1", "a"), _row("new", "x")], [_row("q1", "a"), _row("gone", "y")])

    assert lines[:3] == [
        "=== against the baseline (1 shared questions) ===",
        "identical answers: 1 of 1",
        "questions in only one of the two runs: 2",
    ]


@pytest.mark.parametrize(
    ("data", "complaint"),
    [
        ({"questions": []}, "not a list of saved answers"),
        ([{"question": "q", "retrieved": [1]}], "row 0 has no question, answer and verdict"),
        ([{"question": "q", "answer": "a", "verdict": {"grounded": True}}], "row 0's verdict"),
    ],
)
def test_a_baseline_that_is_not_a_saved_run_is_refused(data: object, complaint: str) -> None:
    """eval.bootstrap saves per-question rows too, under the same file name in
    the README, and they have no answers."""
    with pytest.raises(ValueError, match=complaint):
        baseline_rows(data)


def _command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """main() with the fixtures, a scripted retriever and a fake model."""
    fixtures = Path(__file__).parent / "fixtures"
    records = [_record(1), _record(2)]
    monkeypatch.setattr(
        generation_eval,
        "build_retriever",
        lambda mode, recs, vectors: ScriptedRetriever({"What does SE-0001 do?": [records[0]]}),
    )
    replies = ['It allows keywords. [SE-0001, "Introduction"]', "GROUNDED: true\nCORRECT: true"]

    class _Model(FakeBackend):
        MODEL_NAME = "fake model"

        def __init__(self, model: str | None) -> None:
            super().__init__(replies)

    monkeypatch.setattr(agent.backends, "MLXBackend", _Model)
    golden = tmp_path / "golden.jsonl"
    golden.write_text((fixtures / "golden_sample.jsonl").read_text().splitlines()[0] + "\n")
    return fixtures / "chunks_sample.jsonl", golden


def test_a_wrong_baseline_stops_the_command_before_anything_is_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks, golden = _command(tmp_path, monkeypatch)
    monkeypatch.setattr(agent.backends, "MLXBackend", lambda model: pytest.fail("answered"))
    wrong = tmp_path / "bootstrap.json"
    wrong.write_text(json.dumps([{"question": "q", "retrieved": [1]}]))

    with pytest.raises(SystemExit) as exit:
        generation_eval.main([str(chunks), str(golden), "--baseline", str(wrong)])

    assert exit.value.code == 2
    assert "is not a generation_eval --save file" in capsys.readouterr().err


def test_a_run_is_saved_before_it_is_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks, golden = _command(tmp_path, monkeypatch)
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    generation_eval.main([str(chunks), str(golden), "--save", str(before)])
    capsys.readouterr()

    generation_eval.main(
        [str(chunks), str(golden), "--save", str(after), "--baseline", str(before)]
    )

    out = capsys.readouterr().out
    assert out.index("saved 1 answers") < out.index("identical answers: 1 of 1")
    assert json.loads(after.read_text()) == json.loads(before.read_text())
