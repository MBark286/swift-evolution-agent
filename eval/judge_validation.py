"""How often the judge agrees with the hand-checked reference labels.

Run as: python -m eval.judge_validation [--source {recorded,rerun}]

A judge that has not been validated is an opinion, and a score produced by it
is that opinion restated as a number. This compares the judge's verdicts on 71
real answers against eval/labels/judge_reference.jsonl and reports, per
criterion, the true-positive and true-negative rate.

TNR is the one that matters here and the one an accuracy figure hides: a judge
that says "true" to everything scores a perfect TPR while telling you nothing.
That is not hypothetical - it is exactly what ABSTAINED_CORRECTLY did (TPR
0.98, TNR 0.00), and why eval.judge now decides that criterion mechanically.

--source recorded (the default) scores the verdicts stored with the labelled
answers, so the reported table reproduces without a model. --source rerun
calls the judge again, which is what any change to the judge has to be
measured with, and --model points it at a different one.

A judge is worth adopting when both grounded and correct clear TPR and TNR
of 0.80 against this reference. Until one does, a generation score carries
the judge's own error rate and is reported with it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from agent.backends.base import LLMBackend
from eval.judge import answerable_from_excerpts, check_abstention, judge
from retrieval.dense import ChunkRecord

LABELS_DIR = Path(__file__).parent / "labels"
CRITERIA = ("grounded", "correct", "abstained_correctly")


@dataclass(frozen=True)
class LabelledAnswer:
    answer_id: int
    question: str
    type: str
    is_answerable: bool
    expected_se_numbers: list[int]
    expected_answer_sketch: str
    chunks: list[ChunkRecord]
    answer: str
    recorded_verdict: dict[str, bool]


@dataclass(frozen=True)
class Rates:
    """One criterion's agreement with the reference, split by reference value."""

    true_positives: int
    false_negatives: int
    true_negatives: int
    false_positives: int

    @property
    def tpr(self) -> float | None:
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total else None

    @property
    def tnr(self) -> float | None:
        total = self.true_negatives + self.false_positives
        return self.true_negatives / total if total else None

    def __str__(self) -> str:
        positives = self.true_positives + self.false_negatives
        negatives = self.true_negatives + self.false_positives
        tpr = f"{self.tpr:.2f}" if self.tpr is not None else " n/a"
        tnr = f"{self.tnr:.2f}" if self.tnr is not None else " n/a"
        return f"TPR={tpr} (n={positives:2d})   TNR={tnr} (n={negatives:2d})"


def load_labelled_answers(path: Path | None = None) -> list[LabelledAnswer]:
    """The 71 answers that were labelled by hand, with the chunks they were
    generated from.

    `chunk_index` is not recorded: nothing in judging reads it, and inventing a
    value for it would put a number in a committed file that was never true."""
    path = path or LABELS_DIR / "judge_labeling_set.jsonl"
    answers = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            answers.append(
                LabelledAnswer(
                    answer_id=data["answer_id"],
                    question=data["question"],
                    type=data["type"],
                    is_answerable=data["is_answerable"],
                    expected_se_numbers=data["expected_se_numbers"],
                    expected_answer_sketch=data["expected_answer_sketch"],
                    chunks=[ChunkRecord(chunk_index=0, **c) for c in data["chunks"]],
                    answer=data["answer"],
                    recorded_verdict=data["recorded_verdict"],
                )
            )
    return answers


def load_reference(path: Path | None = None) -> dict[tuple[int, str], bool]:
    """The reference label for each (answer, criterion) that has one.

    Two provenances: "unanimous", where every labeller agreed, and
    "arbitrated", where they did not and a person decided. Contested judgments
    that were never arbitrated are absent, not guessed."""
    path = path or LABELS_DIR / "judge_reference.jsonl"
    reference = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            reference[(data["answer_id"], data["criterion"])] = data["value"]
    return reference


def rates(
    verdicts: dict[int, dict[str, bool]],
    reference: dict[tuple[int, str], bool],
    criterion: str,
) -> Rates:
    counts = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
    for (answer_id, labelled), expected in reference.items():
        if labelled != criterion or answer_id not in verdicts:
            continue
        said = verdicts[answer_id][criterion]
        counts["tp" if said else "fn"] += 1 if expected else 0
        counts["fp" if said else "tn"] += 0 if expected else 1
    return Rates(counts["tp"], counts["fn"], counts["tn"], counts["fp"])


def mechanical_verdicts(answers: list[LabelledAnswer]) -> dict[int, dict[str, bool]]:
    """What eval.judge decides about abstention without asking a model at all.

    `cited` is mechanical too, but the reference labels never covered it: it
    was taken away from the model judge on a single observed failure, not on a
    measured rate, and that is worth saying rather than implying otherwise."""
    return {
        a.answer_id: {"abstained_correctly": check_abstention(a.answer, a.is_answerable)}
        for a in answers
    }


def stale_abstention_labels(answers: list[LabelledAnswer]) -> list[int]:
    """Answers whose abstention label was decided under the superseded rule.

    `abstained_correctly` used to ask whether the corpus can answer the
    question; it now asks whether the excerpts in front of the model could.
    The two differ exactly where retrieval missed, and the reference labels
    predate the change, so on those answers a rerun is being scored against a
    question nobody is asking any more. Reporting the rate without saying so
    would turn a definition change into an apparent regression."""
    return [
        a.answer_id
        for a in answers
        if a.is_answerable != answerable_from_excerpts(a.expected_se_numbers, a.chunks)
    ]


def rerun_verdicts(
    answers: list[LabelledAnswer], backend: LLMBackend, progress: bool = True
) -> dict[int, dict[str, bool]]:
    """Judging is the one place a bigger model is affordable: it reads the same
    excerpts the answering model was given and writes two words, and it never
    runs in the serving path. The backend is a parameter, not a model name, so
    that a candidate judge can be scored against the reference before anything
    depends on it - and so that this loop is testable without one."""
    verdicts = {}
    for i, answer in enumerate(answers, start=1):
        if progress:
            print(f"[{i}/{len(answers)}] answer {answer.answer_id}", file=sys.stderr)
        verdict = judge(
            backend,
            answer.question,
            answer.answer,
            answer.chunks,
            answer.expected_answer_sketch,
            answer.expected_se_numbers,
        )
        verdicts[answer.answer_id] = {
            "grounded": verdict.grounded,
            "correct": verdict.correct,
            "abstained_correctly": verdict.abstained_correctly,
        }
    return verdicts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["recorded", "rerun"], default="recorded")
    parser.add_argument("--model", default=None, help="model to judge with, when --source rerun")
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    answers = load_labelled_answers(args.labels)
    reference = load_reference(args.reference)
    print(f"{len(answers)} labelled answers, {len(reference)} reference judgments")

    if args.source == "rerun":
        from agent.backends import MLXBackend

        verdicts = rerun_verdicts(answers, MLXBackend(args.model))
    else:
        verdicts = {a.answer_id: dict(a.recorded_verdict) for a in answers}

    label = args.model if args.source == "rerun" and args.model else args.source
    print(f"\n=== the model judge ({label}), against the reference ===")
    print(f"{'criterion':<22} {'rates':<44} meets the 0.80 bar")
    stale = stale_abstention_labels(answers)
    for criterion in CRITERIA:
        result = rates(verdicts, reference, criterion)
        clears = (
            result.tpr is not None
            and result.tnr is not None
            and min(result.tpr, result.tnr) >= 0.80
        )
        note = "yes" if clears else "no"
        if criterion == "abstained_correctly" and args.source == "rerun" and stale:
            note = f"not comparable, {len(stale)} labels predate the rule change"
        print(f"  {criterion:<22} {str(result):<44} {note}")

    mechanical = mechanical_verdicts(answers)
    print(
        "\n=== the same criterion, decided mechanically under the rule the labels used ==="
    )
    print(f"  {'abstained_correctly':<22} {rates(mechanical, reference, 'abstained_correctly')}")
    if stale:
        print(
            f"\n{len(stale)} answers are answerable from the corpus but not from their excerpts "
            f"({', '.join(str(i) for i in stale)})."
        )
        print(
            "Their abstention labels answer the question the criterion asked before it was fixed."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
