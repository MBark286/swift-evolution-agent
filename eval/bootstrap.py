"""Confidence intervals for recall@k and MRR, and paired deltas between two runs.

Run as: python -m eval.bootstrap <chunks.jsonl> <golden.jsonl> [--split S]
                                [--k K] [--mode {dense,hybrid}]
                                [--save run.json] [--baseline other.json]

A single number on a 40-question set says almost nothing on its own: the
difference between 0.90 and 0.93 there is one question. Every retrieval number
this project reports carries an interval, and every comparison between two
configurations is paired - the same questions resampled for both runs, so the
interval measures the change rather than the spread of the question set.

The resampling is seeded, so a reported interval is reproducible exactly.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from eval.retrieval_eval import (
    QuestionResult,
    Retriever,
    build_retriever,
    evaluate_per_question,
    load_chunk_records,
    load_golden_set,
)

RESAMPLES = 3000
SEED = 0
CONFIDENCE = 0.95


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}] (n={self.n})"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentiles(samples: list[float], confidence: float) -> tuple[float, float]:
    samples.sort()
    tail = (1.0 - confidence) / 2.0
    low = samples[int(tail * (len(samples) - 1))]
    high = samples[int((1.0 - tail) * (len(samples) - 1))]
    return low, high


def bootstrap_ci(
    values: Sequence[float],
    resamples: int = RESAMPLES,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
) -> Interval:
    """Percentile bootstrap interval for the mean of `values`."""
    if not values:
        return Interval(0.0, 0.0, 0.0, 0)
    rng = random.Random(seed)
    n = len(values)
    means = [_mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples)]
    low, high = _percentiles(means, confidence)
    return Interval(_mean(values), low, high, n)


def paired_delta_ci(
    after: Sequence[float],
    before: Sequence[float],
    resamples: int = RESAMPLES,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
) -> Interval:
    """Interval for the mean of (after - before), resampled question by question.

    Pairing matters: two configurations answer the *same* questions, so the
    question-to-question variance that dominates an unpaired comparison
    cancels. An interval that contains zero means the change was not measured,
    not that it does not exist."""
    if len(after) != len(before):
        raise ValueError(f"paired comparison needs equal lengths, got {len(after)}, {len(before)}")
    return bootstrap_ci(
        [a - b for a, b in zip(after, before, strict=True)],
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )


def to_rows(results: list[QuestionResult]) -> list[dict[str, object]]:
    """A run reduced to what a comparison needs, stable enough to store."""
    return [
        {
            "question": r.question.question,
            "type": r.question.type,
            "expected_se_numbers": r.question.expected_se_numbers,
            "supporting_se_numbers": r.question.supporting_se_numbers,
            "recall": r.recall,
            "supporting_recall": r.supporting_recall,
            "reciprocal_rank": r.reciprocal_rank,
            "retrieved_se_numbers": r.retrieved_se_numbers,
        }
        for r in results
    ]


def align(after: list[dict], before: list[dict]) -> tuple[list[dict], list[dict]]:
    """Both runs restricted to the questions they share, in one order.

    Two runs of the same set normally line up exactly; they stop lining up the
    moment one of them was measured on a different split or an edited set, and
    silently comparing those would invent a difference out of nothing."""
    index = {row["question"]: row for row in before}
    shared = [row for row in after if row["question"] in index]
    return shared, [index[row["question"]] for row in shared]


def report(rows: list[dict], title: str, resamples: int = RESAMPLES, seed: int = SEED) -> None:
    print(f"=== {title} ===")
    for metric, label in (("recall", "recall@k"), ("reciprocal_rank", "MRR")):
        print(f"  {label:<10} {bootstrap_ci([r[metric] for r in rows], resamples, seed)}")

    supporting = [r["supporting_recall"] for r in rows if r.get("supporting_recall") is not None]
    if supporting:
        interval = bootstrap_ci(supporting, resamples, seed)
        print(f"  {'supporting':<10} {interval}")
        print("             (proposals that complete an answer, not required to have found it)")

    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)
    print("  by question type:")
    for question_type, group in sorted(by_type.items()):
        interval = bootstrap_ci([r["recall"] for r in group], resamples, seed)
        print(f"    {question_type:<12} recall {interval}")


def report_delta(
    after: list[dict], before: list[dict], resamples: int = RESAMPLES, seed: int = SEED
) -> None:
    after, before = align(after, before)
    print(f"=== paired delta against the baseline ({len(after)} shared questions) ===")
    for metric, label in (("recall", "recall@k"), ("reciprocal_rank", "MRR")):
        interval = paired_delta_ci(
            [r[metric] for r in after], [r[metric] for r in before], resamples, seed
        )
        verdict = "no measured effect" if interval.low <= 0.0 <= interval.high else "measured"
        print(f"  {label:<10} {interval}  {verdict}")


def run(retriever: Retriever, golden_path: Path, split: str, k: int) -> list[dict[str, object]]:
    golden = load_golden_set(golden_path, None if split == "all" else split)
    return to_rows(evaluate_per_question(retriever, golden, k=k))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path)
    parser.add_argument("golden_path", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid")
    parser.add_argument("--split", default="dev", help="dev, heldout, forum, or all")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save", type=Path, help="write this run's per-question rows here")
    parser.add_argument("--baseline", type=Path, help="compare against rows saved earlier")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    records = load_chunk_records(args.chunks_path)
    retriever = build_retriever(args.mode, records)
    rows = run(retriever, args.golden_path, args.split, args.k)

    print(f"mode: {args.mode}  split: {args.split}  k: {args.k}  corpus: {len(records)} chunks")
    report(rows, f"{args.golden_path.name} [{args.split}]", args.resamples, args.seed)
    if args.baseline:
        report_delta(rows, json.loads(args.baseline.read_text()), args.resamples, args.seed)
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {len(rows)} rows to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
