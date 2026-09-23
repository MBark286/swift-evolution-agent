"""Answer every question in a set, score each answer, and report the three
cases separately.

Run as: python -m eval.generation_eval <chunks.jsonl> <golden.jsonl>
                                       [--split S] [--k K] [--vectors PATH]
                                       [--save rows.json] [--baseline rows.json]

A single generation score mixes three different failures into one number:

- RETRIEVED, the question is answerable and retrieval found its proposal. This
  is the only bucket where the generator is being measured at all.
- MISSED, the question is answerable and retrieval did not find its proposal.
  Here "I don't know" is the correct answer, and a confident one is the
  dangerous failure. A low score in this bucket is a retrieval problem wearing
  a generation problem's clothes.
- UNANSWERABLE, nothing in the corpus answers the question, so abstaining is
  the whole job.

Reporting them together hides which of the three is actually broken, and on
this project it did: 3 of the 9 refused answerable questions were MISSED, and
were being counted as generation failures.

--baseline compares the run with the rows another run saved, question by
question: how many answers are byte for byte the same, which ones changed,
and for each criterion how many answers passed it only after and only
before. A change that should not move any answer is measured by the first
number, which has to be all of them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.backends.base import LLMBackend
from agent.loop import answer_question
from eval.judge import JudgeVerdict, answerable_from_excerpts, judge
from eval.retrieval_eval import (
    GoldenQuestion,
    Retriever,
    build_retriever,
    load_chunk_records,
    load_golden_set,
)

CRITERIA = ("grounded", "correct", "cited", "abstained_correctly")
BUCKETS = ("retrieved", "missed", "unanswerable")


@dataclass(frozen=True)
class ScoredAnswer:
    question: GoldenQuestion
    answer: str
    retrieved_se_numbers: list[int | None]
    answerable: bool
    verdict: JudgeVerdict

    @property
    def bucket(self) -> str:
        if not self.question.expected_se_numbers:
            return "unanswerable"
        return "retrieved" if self.answerable else "missed"


def score_answers(
    retriever: Retriever,
    backend: LLMBackend,
    golden: list[GoldenQuestion],
    k: int = 5,
    progress: bool = True,
    judge_backend: LLMBackend | None = None,
) -> list[ScoredAnswer]:
    """`backend` answers and `judge_backend` grades, defaulting to the same one.

    They have to be separable. With one backend doing both, swapping the
    answering model silently swaps the judge, and the difference between two
    runs is then two changes at once and means neither. The judge is the
    measuring instrument: it is pinned while the thing being measured moves.

    Their agreement with hand-checked labels differs enough to matter, so
    which one graded a run belongs in the run's provenance: on the same 71
    answers, Llama-3.2-3B scores 0.69/0.79 on `correct` and Qwen2.5-7B
    0.88/0.95 (eval/results/judge.md)."""
    judging = judge_backend if judge_backend is not None else backend
    scored = []
    for i, question in enumerate(golden, start=1):
        if progress:
            print(f"[{i}/{len(golden)}] {question.question[:70]}", file=sys.stderr)
        result = answer_question(question.question, retriever, backend, k=k)
        verdict = judge(
            judging,
            question.question,
            result.answer,
            result.chunks,
            question.expected_answer_sketch,
            question.expected_se_numbers,
        )
        scored.append(
            ScoredAnswer(
                question=question,
                answer=result.answer,
                retrieved_se_numbers=[c.se_number for c in result.chunks],
                answerable=answerable_from_excerpts(question.expected_se_numbers, result.chunks),
                verdict=verdict,
            )
        )
    return scored


def report(scored: list[ScoredAnswer]) -> None:
    by_bucket: dict[str, list[ScoredAnswer]] = defaultdict(list)
    for answer in scored:
        by_bucket[answer.bucket].append(answer)

    for bucket in BUCKETS:
        group = by_bucket.get(bucket, [])
        print(f"\n=== {bucket} (n={len(group)}) ===")
        if not group:
            continue
        for criterion in CRITERIA:
            values = [getattr(a.verdict, criterion) for a in group]
            applicable = [v for v in values if v is not None]
            if not applicable:
                print(f"  {criterion:<22} not applicable to any answer here")
                continue
            share = sum(applicable) / len(applicable)
            skipped = len(values) - len(applicable)
            suffix = f"  ({skipped} not applicable)" if skipped else ""
            print(f"  {criterion:<22} {share:.2f} of {len(applicable)}{suffix}")
        scores = [a.verdict.score() for a in group]
        passed = sum(p for p, _ in scores)
        total = sum(t for _, t in scores)
        print(f"  {'criteria passed':<22} {passed}/{total} = {passed / total:.2f}")


def to_rows(scored: list[ScoredAnswer]) -> list[dict[str, object]]:
    return [
        {
            "question": a.question.question,
            "type": a.question.type,
            "bucket": a.bucket,
            "expected_se_numbers": a.question.expected_se_numbers,
            "retrieved_se_numbers": a.retrieved_se_numbers,
            "answer": a.answer,
            "verdict": {c: getattr(a.verdict, c) for c in CRITERIA},
        }
        for a in scored
    ]


def baseline_rows(data: object) -> list[dict[str, Any]]:
    """`data` as the rows a --save wrote, or ValueError saying what is missing.
    Checked before the run, so a wrong file cannot end an hour of answering."""
    if not isinstance(data, list):
        raise ValueError("it is not a list of saved answers")
    for i, row in enumerate(data):
        if not isinstance(row, dict) or not {"question", "answer", "verdict"} <= row.keys():
            raise ValueError(f"row {i} has no question, answer and verdict")
        verdict = row["verdict"]
        if not isinstance(verdict, dict) or not set(CRITERIA) <= verdict.keys():
            raise ValueError(f"row {i}'s verdict does not have {', '.join(CRITERIA)}")
    return data


def compare(rows: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> list[str]:
    """The lines --baseline prints, pairing rows with baseline rows by question."""
    before = {row["question"]: row for row in baseline}
    shared = [row for row in rows if row["question"] in before]
    changed = [row for row in shared if row["answer"] != before[row["question"]]["answer"]]
    lines = [
        f"=== against the baseline ({len(shared)} shared questions) ===",
        f"identical answers: {len(shared) - len(changed)} of {len(shared)}",
    ]
    unpaired = len(rows) - len(shared) + len(set(before) - {row["question"] for row in rows})
    if unpaired:
        lines.append(f"questions in only one of the two runs: {unpaired}")
    lines.extend(f"  changed: {row['question'][:70]}" for row in changed)
    for criterion in CRITERIA:
        pairs = [
            (before[row["question"]]["verdict"][criterion], row["verdict"][criterion])
            for row in shared
        ]
        gained = sum(1 for was, now in pairs if was is False and now is True)
        lost = sum(1 for was, now in pairs if was is True and now is False)
        moved = sum(1 for was, now in pairs if (was is None) != (now is None))
        suffix = f", {moved} changed whether it applies" if moved else ""
        lines.append(f"  {criterion:<22} passed only after: {gained}, only before: {lost}{suffix}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path)
    parser.add_argument("golden_path", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid")
    parser.add_argument("--split", default="dev", help="dev, heldout, forum, or all")
    parser.add_argument(
        "--vectors",
        type=Path,
        help="load the corpus embeddings ingest.embed saved instead of computing them",
    )
    parser.add_argument("--save", type=Path, help="write the scored answers here")
    parser.add_argument("--baseline", type=Path, help="compare against answers saved earlier")
    parser.add_argument("--model", default=None, help="model that answers")
    parser.add_argument(
        "--judge-model",
        default=None,
        help="model that grades; defaults to the answering model, and should be pinned "
        "across any comparison of answering models",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    from agent.backends import MLXBackend

    records = load_chunk_records(args.chunks_path)
    golden = load_golden_set(args.golden_path, None if args.split == "all" else args.split)
    baseline = None
    if args.baseline:
        try:
            baseline = baseline_rows(json.loads(args.baseline.read_text(encoding="utf-8")))
        except ValueError as e:
            parser.error(f"{args.baseline} is not a generation_eval --save file: {e}")
    retriever = build_retriever(args.mode, records, args.vectors)
    print(f"corpus: {len(records)} chunks, questions: {len(golden)}", file=sys.stderr)

    backend = MLXBackend(args.model)
    judge_backend = MLXBackend(args.judge_model) if args.judge_model else backend
    print(
        f"answering: {args.model or MLXBackend.MODEL_NAME}\n"
        f"judging:   {args.judge_model or args.model or MLXBackend.MODEL_NAME}",
        file=sys.stderr,
    )
    scored = score_answers(retriever, backend, golden, k=args.k, judge_backend=judge_backend)
    report(scored)
    rows = to_rows(scored)
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nsaved {len(scored)} answers to {args.save}")
    if baseline is not None:
        print()
        for line in compare(rows, baseline):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
