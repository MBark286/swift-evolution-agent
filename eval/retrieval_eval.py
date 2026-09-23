"""Compute recall@k and MRR against the golden set, for dense-only or hybrid retrieval.

Run as: python -m eval.retrieval_eval <chunks.jsonl> <golden.jsonl> [--k K]
                                       [--mode {dense,hybrid}]

Unanswerable questions are excluded from recall@k/MRR: there is no SE
number to rank, so those two metrics only cover the answerable subset.
Their count is still reported, since abstention on them is a separate,
future guardrail metric, not zero here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient

from retrieval.bm25 import BM25Index
from retrieval.dense import ChunkRecord, DenseRetriever, embedding_text, load_chunk_records
from retrieval.embeddings import FastEmbedEmbedder
from retrieval.hybrid import HybridRetriever
from retrieval.rerank import CrossEncoderReranker
from retrieval.vectors import check_against, load_vectors


class _SearchResult(Protocol):
    chunk: ChunkRecord


class Retriever(Protocol):
    def search(self, query: str, k: int) -> Sequence[_SearchResult]: ...


@dataclass(frozen=True)
class GoldenQuestion:
    """`expected_se_numbers` are the proposals an answer cannot do without.
    `supporting_se_numbers` are the ones that complete it.

    The two were one field, and it measured the wrong thing. "Why are
    Regex.firstMatch(in:) and friends marked throws?" is answered by SE-0350,
    which declares them throwing; SE-0351 and SE-0357 say where the errors
    come from. Requiring all three scored a system that found the answer at
    2 out of 3. Requiring none of them cannot tell a complete answer from a
    partial one. They are separate questions and get separate numbers.

    A comparison question is not this shape: "what is the difference between
    any and some" needs both of its proposals, and both stay required."""

    question: str
    expected_se_numbers: list[int]
    type: str
    expected_answer_sketch: str
    split: str = "dev"
    supporting_se_numbers: list[int] = field(default_factory=list)


def load_golden_set(path: Path, split: str | None = None) -> list[GoldenQuestion]:
    """Every question, or only those in `split` ("dev" or "heldout").

    The split exists because every retrieval number this project reported
    before it was measured on the same questions the changes were tuned
    against. Tuning reads "dev"; "heldout" is measured once, at the end of a
    line of work, to find out how much of the dev gain was real. A question
    with no split recorded counts as dev - it has already been seen."""
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            question = GoldenQuestion(
                question=data["question"],
                expected_se_numbers=data["expected_se_numbers"],
                type=data["type"],
                expected_answer_sketch=data["expected_answer_sketch"],
                split=data.get("split", "dev"),
                supporting_se_numbers=data.get("supporting_se_numbers", []),
            )
            if split is None or question.split == split:
                questions.append(question)
    return questions


@dataclass(frozen=True)
class EvalReport:
    k: int
    recall_at_k: float
    mrr: float
    num_questions: int
    num_answerable: int


@dataclass(frozen=True)
class QuestionResult:
    """One answerable question's contribution to recall@k and MRR.

    Kept per question, not just averaged, because a confidence interval and a
    by-type breakdown both need the individual values, and retrieval is far
    too slow to re-run once per reported number (see eval.bootstrap)."""

    question: GoldenQuestion
    recall: float
    reciprocal_rank: float
    retrieved_se_numbers: list[int | None]
    supporting_recall: float | None


def evaluate_per_question(
    retriever: Retriever, golden: list[GoldenQuestion], k: int = 5
) -> list[QuestionResult]:
    """recall@k: for each question, the fraction of its expected SE numbers that
    appear anywhere in the top k (partial credit for multi-answer 'comparison'
    questions - finding one of two expected proposals is 0.5, not a full hit).
    MRR: 1/rank of the first expected SE number seen (0 if none), which is the
    standard definition regardless of how many answers a question expects -
    MRR asks how fast you see *a* relevant result, not all of them.
    Unanswerable questions are skipped: they have no SE number to rank."""
    results: list[QuestionResult] = []

    for question in golden:
        if not question.expected_se_numbers:
            continue
        expected = set(question.expected_se_numbers)
        hits = retriever.search(question.question, k=k)
        retrieved = [hit.chunk.se_number for hit in hits]

        rank = next((i for i, se in enumerate(retrieved, start=1) if se in expected), None)
        supporting = set(question.supporting_se_numbers)
        results.append(
            QuestionResult(
                question=question,
                recall=len(set(retrieved) & expected) / len(expected),
                reciprocal_rank=1.0 / rank if rank is not None else 0.0,
                retrieved_se_numbers=retrieved,
                supporting_recall=(
                    len(set(retrieved) & supporting) / len(supporting) if supporting else None
                ),
            )
        )
    return results


def evaluate(retriever: Retriever, golden: list[GoldenQuestion], k: int = 5) -> EvalReport:
    """recall@k and MRR, averaged over the answerable questions only."""
    results = evaluate_per_question(retriever, golden, k=k)
    denominator = len(results) or 1
    return EvalReport(
        k=k,
        recall_at_k=sum(r.recall for r in results) / denominator,
        mrr=sum(r.reciprocal_rank for r in results) / denominator,
        num_questions=len(golden),
        num_answerable=len(results),
    )


def build_retriever(
    mode: str, records: list[ChunkRecord], vectors_path: Path | None = None
) -> Retriever:
    """With `vectors_path`, the corpus embeddings ingest.embed saved are loaded
    instead of computed, which takes about ten minutes, after the same checks
    the app makes: retrieval.vectors raises VectorFileError if they were
    computed from other chunks or by another model."""
    embedder = FastEmbedEmbedder()
    vectors = None
    if vectors_path is not None:
        texts = [embedding_text(record) for record in records]
        vectors = load_vectors(
            vectors_path, texts, FastEmbedEmbedder.MODEL_NAME, FastEmbedEmbedder.DIMENSION
        )
        check_against(embedder, texts, vectors)
    dense = DenseRetriever(embedder, QdrantClient(location=":memory:"))
    if mode == "dense":
        dense.build(records, vectors)
        return dense

    hybrid = HybridRetriever(dense, BM25Index(), CrossEncoderReranker())
    hybrid.build(records, vectors)
    return hybrid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks_path", type=Path)
    parser.add_argument("golden_path", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="hybrid")
    parser.add_argument(
        "--split",
        choices=["dev", "heldout", "all"],
        default="dev",
        help="dev while tuning; heldout once at the end (see load_golden_set)",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    records = load_chunk_records(args.chunks_path)
    golden = load_golden_set(args.golden_path, None if args.split == "all" else args.split)
    retriever = build_retriever(args.mode, records)

    report = evaluate(retriever, golden, k=args.k)
    unanswerable = report.num_questions - report.num_answerable
    print(f"mode: {args.mode}  split: {args.split}")
    print(f"corpus: {len(records)} chunks, golden set: {report.num_questions} questions")
    print(f"answerable: {report.num_answerable}, unanswerable: {unanswerable}")
    print(f"recall@{report.k}: {report.recall_at_k:.3f}")
    print(f"MRR: {report.mrr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
