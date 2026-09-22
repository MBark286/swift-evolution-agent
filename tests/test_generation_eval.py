"""The three buckets a generation score has to be split into - no model, no retrieval."""

from __future__ import annotations

from collections.abc import Sequence

from agent.backends.fake import FakeBackend
from eval.generation_eval import BUCKETS, ScoredAnswer, score_answers, to_rows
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
