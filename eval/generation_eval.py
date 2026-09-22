"""Answer every question in a set, score each answer, and report the three
cases separately.

Run as: python -m eval.generation_eval <chunks.jsonl> <golden.jsonl>
                                       [--split S] [--k K] [--save rows.json]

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
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path)
    parser.add_argument("golden_path", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid")
    parser.add_argument("--split", default="dev", help="dev, heldout, forum, or all")
    parser.add_argument("--save", type=Path, help="write the scored answers here")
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
    retriever = build_retriever(args.mode, records)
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
    if args.save:
        args.save.write_text(
            json.dumps(to_rows(scored), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nsaved {len(scored)} answers to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
