"""Compute recall@k and MRR for dense retrieval against the golden set.

Run as: python -m eval.retrieval_eval <chunks.jsonl> <golden.jsonl> [--k K]

Unanswerable questions are excluded from recall@k/MRR: there is no SE
number to rank, so those two metrics only cover the answerable subset.
Their count is still reported, since abstention on them is a separate,
future guardrail metric (docs/SPEC.md section 4), not zero here.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from retrieval.dense import DenseRetriever, load_chunk_records
from retrieval.embeddings import FastEmbedEmbedder


@dataclass(frozen=True)
class GoldenQuestion:
    question: str
    expected_se_numbers: list[int]
    type: str
    expected_answer_sketch: str


def load_golden_set(path: Path) -> list[GoldenQuestion]:
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            questions.append(
                GoldenQuestion(
                    question=data["question"],
                    expected_se_numbers=data["expected_se_numbers"],
                    type=data["type"],
                    expected_answer_sketch=data["expected_answer_sketch"],
                )
            )
    return questions


@dataclass(frozen=True)
class EvalReport:
    k: int
    recall_at_k: float
    mrr: float
    num_questions: int
    num_answerable: int


def evaluate(retriever: DenseRetriever, golden: list[GoldenQuestion], k: int = 5) -> EvalReport:
    """recall@k: for each question, the fraction of its expected SE numbers that
    appear anywhere in the top k (partial credit for multi-answer 'comparison'
    questions - finding one of two expected proposals is 0.5, not a full hit).
    MRR: 1/rank of the first expected SE number seen (0 if none), which is the
    standard definition regardless of how many answers a question expects -
    MRR asks how fast you see *a* relevant result, not all of them.
    Both are averaged over answerable questions only."""
    answerable = [q for q in golden if q.expected_se_numbers]
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []

    for question in answerable:
        expected = set(question.expected_se_numbers)
        results = retriever.search(question.question, k=k)

        found = {result.chunk.se_number for result in results} & expected
        recalls.append(len(found) / len(expected))

        rank = None
        for i, result in enumerate(results, start=1):
            if result.chunk.se_number in expected:
                rank = i
                break
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

    denominator = len(answerable) or 1
    return EvalReport(
        k=k,
        recall_at_k=sum(recalls) / denominator,
        mrr=sum(reciprocal_ranks) / denominator,
        num_questions=len(golden),
        num_answerable=len(answerable),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path)
    parser.add_argument("golden_path", type=Path)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    records = load_chunk_records(args.chunks_path)
    golden = load_golden_set(args.golden_path)

    retriever = DenseRetriever(FastEmbedEmbedder(), QdrantClient(location=":memory:"))
    retriever.build(records)

    report = evaluate(retriever, golden, k=args.k)
    unanswerable = report.num_questions - report.num_answerable
    print(f"corpus: {len(records)} chunks, golden set: {report.num_questions} questions")
    print(f"answerable: {report.num_answerable}, unanswerable: {unanswerable}")
    print(f"recall@{report.k}: {report.recall_at_k:.3f}")
    print(f"MRR: {report.mrr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
