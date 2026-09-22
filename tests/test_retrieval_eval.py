"""recall@k and MRR arithmetic, exercised with FakeEmbedder so geometry is exact
and no model or network is needed."""

from __future__ import annotations

import math
from pathlib import Path

from qdrant_client import QdrantClient

from eval.retrieval_eval import (
    GoldenQuestion,
    evaluate,
    evaluate_per_question,
    load_golden_set,
)
from retrieval.bm25 import BM25Index
from retrieval.dense import ChunkRecord, DenseRetriever, context_header
from retrieval.embeddings import FakeEmbedder
from retrieval.hybrid import HybridRetriever
from retrieval.rerank import FakeReranker


def _record(se_number: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section="Introduction",
        chunk_index=0,
        text=text,
    )


def _indexed(record: ChunkRecord) -> str:
    """The exact string DenseRetriever.build() embeds for a record."""
    return f"{context_header(record)}\n{record.text}"


def _retriever(tmp_path: Path, vectors: dict[str, list[float]], records: list[ChunkRecord]):
    embedder = FakeEmbedder(vectors, dimension=2)
    retriever = DenseRetriever(embedder, QdrantClient(path=str(tmp_path / "qdrant")))
    retriever.build(records)
    return retriever


def test_load_golden_set() -> None:
    questions = load_golden_set(Path(__file__).parent / "fixtures" / "golden_sample.jsonl")
    assert len(questions) == 2
    assert questions[0].type == "lookup"
    assert questions[1].expected_se_numbers == []


def test_load_golden_set_filters_by_split() -> None:
    path = Path(__file__).parent / "fixtures" / "golden_split_sample.jsonl"

    dev = load_golden_set(path, split="dev")
    heldout = load_golden_set(path, split="heldout")

    assert [q.expected_se_numbers for q in heldout] == [[2]]
    # the question with no split recorded counts as dev: it has already been seen
    assert [q.expected_se_numbers for q in dev] == [[1], [3]]


def test_load_golden_set_without_a_split_returns_everything() -> None:
    path = Path(__file__).parent / "fixtures" / "golden_split_sample.jsonl"

    assert len(load_golden_set(path)) == 3


def test_recall_and_mrr_when_top_hit_is_correct(tmp_path: Path) -> None:
    records = [_record(1, "about A"), _record(2, "about B")]
    vectors = {_indexed(records[0]): [1.0, 0.0], _indexed(records[1]): [0.0, 1.0], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)
    golden = [
        GoldenQuestion(
            question="q", expected_se_numbers=[1], type="lookup", expected_answer_sketch=""
        )
    ]

    report = evaluate(retriever, golden, k=5)

    assert report.recall_at_k == 1.0
    assert report.mrr == 1.0


def test_mrr_penalizes_a_lower_rank(tmp_path: Path) -> None:
    far, mid, near = _record(1, "far"), _record(2, "mid"), _record(3, "near")
    records = [far, mid, near]
    vectors = {
        _indexed(far): [-1.0, 0.0],
        _indexed(mid): [0.0, 1.0],
        _indexed(near): [0.9, 0.1],
        "q": [1.0, 0.0],
    }
    retriever = _retriever(tmp_path, vectors, records)
    # expected match (se_number 1, "far") ranks 3rd for this query.
    golden = [
        GoldenQuestion(
            question="q", expected_se_numbers=[1], type="lookup", expected_answer_sketch=""
        )
    ]

    report = evaluate(retriever, golden, k=5)

    assert report.recall_at_k == 1.0
    assert abs(report.mrr - 1 / 3) < 1e-9


def test_miss_outside_k_scores_zero(tmp_path: Path) -> None:
    # Cosine similarity is undefined for a zero vector, so rank by angle instead:
    # text i sits at i*10 degrees from the query: cosine similarity decreases
    # monotonically as i grows, giving a deterministic rank order 0..9.
    records = [_record(i, f"text {i}") for i in range(10)]
    vectors = {
        _indexed(r): [math.cos(math.radians(i * 10)), math.sin(math.radians(i * 10))]
        for i, r in enumerate(records)
    }
    vectors["q"] = [1.0, 0.0]
    retriever = _retriever(tmp_path, vectors, records)
    # se_number 9 sits at rank 10 (farthest angle): falls outside k=3.
    golden = [
        GoldenQuestion(
            question="q", expected_se_numbers=[9], type="lookup", expected_answer_sketch=""
        )
    ]

    report = evaluate(retriever, golden, k=3)

    assert report.recall_at_k == 0.0
    assert report.mrr == 0.0


def test_recall_gives_partial_credit_for_a_multi_answer_question(tmp_path: Path) -> None:
    # expected_se_numbers=[1, 2]: only se_number 1 is in the corpus/top-k at all,
    # se_number 2 doesn't exist here, so recall should be 1/2, not 1.0 or 0.0.
    records = [_record(1, "about A")]
    vectors = {_indexed(records[0]): [1.0, 0.0], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)
    golden = [
        GoldenQuestion(
            question="q", expected_se_numbers=[1, 2], type="comparison", expected_answer_sketch=""
        )
    ]

    report = evaluate(retriever, golden, k=5)

    assert report.recall_at_k == 0.5
    # MRR is about the first hit, not completeness: se_number 1 is found at rank 1.
    assert report.mrr == 1.0


def test_unanswerable_questions_are_excluded_from_recall_and_mrr(tmp_path: Path) -> None:
    records = [_record(1, "about A")]
    vectors = {_indexed(records[0]): [1.0, 0.0], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)
    golden = [
        GoldenQuestion(
            question="q", expected_se_numbers=[1], type="lookup", expected_answer_sketch=""
        ),
        GoldenQuestion(
            question="unanswerable",
            expected_se_numbers=[],
            type="unanswerable",
            expected_answer_sketch="",
        ),
    ]

    report = evaluate(retriever, golden, k=5)

    assert report.num_questions == 2
    assert report.num_answerable == 1
    assert report.recall_at_k == 1.0


def test_evaluate_works_with_a_hybrid_retriever_too(tmp_path: Path) -> None:
    records = [_record(1, "about A"), _record(2, "about B")]
    vectors = {_indexed(records[0]): [1.0, 0.0], _indexed(records[1]): [0.0, 1.0], "q": [1.0, 0.0]}
    dense = DenseRetriever(
        FakeEmbedder(vectors, dimension=2), QdrantClient(path=str(tmp_path / "qdrant"))
    )
    hybrid = HybridRetriever(dense, BM25Index(), FakeReranker({"about A": 1.0, "about B": 0.0}))
    hybrid.build(records)
    golden = [
        GoldenQuestion(
            question="q", expected_se_numbers=[1], type="lookup", expected_answer_sketch=""
        )
    ]

    report = evaluate(hybrid, golden, k=5)

    assert report.recall_at_k == 1.0
    assert report.mrr == 1.0
    assert report.mrr == 1.0


def _q(text: str, expected: list[int], supporting: list[int] | None = None) -> GoldenQuestion:
    return GoldenQuestion(
        question=text,
        expected_se_numbers=expected,
        type="identify",
        expected_answer_sketch="",
        supporting_se_numbers=supporting or [],
    )


def test_a_supporting_proposal_is_not_required_to_score_the_row(tmp_path: Path) -> None:
    """The row this exists for: SE-0350 declares the Regex methods throwing,
    SE-0351 and SE-0357 say where the errors come from. Finding the answer and
    missing a complement used to score 1 out of 3."""
    answer, complement = _record(350, "answer"), _record(351, "complement")
    records = [answer, complement]
    vectors = {_indexed(answer): [1.0, 0.0], _indexed(complement): [0.0, 1.0], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)

    results = evaluate_per_question(retriever, [_q("q", [350], [351, 357])], k=1)

    assert results[0].recall == 1.0
    assert results[0].supporting_recall == 0.0


def test_supporting_recall_counts_the_complements_that_were_found(tmp_path: Path) -> None:
    answer, complement = _record(350, "answer"), _record(351, "complement")
    records = [answer, complement]
    vectors = {_indexed(answer): [1.0, 0.0], _indexed(complement): [0.9, 0.1], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)

    results = evaluate_per_question(retriever, [_q("q", [350], [351, 357])], k=5)

    assert results[0].supporting_recall == 0.5


def test_a_row_with_no_supporting_proposals_reports_none_not_zero(tmp_path: Path) -> None:
    """Zero would drag the average down with rows that have nothing to find."""
    records = [_record(1, "about A")]
    vectors = {_indexed(records[0]): [1.0, 0.0], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)

    results = evaluate_per_question(retriever, [_q("q", [1])], k=5)

    assert results[0].supporting_recall is None


def test_a_comparison_question_keeps_both_of_its_proposals_required(tmp_path: Path) -> None:
    records = [_record(335, "any"), _record(244, "some")]
    vectors = {_indexed(records[0]): [1.0, 0.0], _indexed(records[1]): [0.0, 1.0], "q": [1.0, 0.0]}
    retriever = _retriever(tmp_path, vectors, records)

    results = evaluate_per_question(retriever, [_q("q", [335, 244])], k=1)

    assert results[0].recall == 0.5
    assert results[0].supporting_recall is None


def test_load_golden_set_defaults_supporting_to_empty() -> None:
    questions = load_golden_set(Path(__file__).parent / "fixtures" / "golden_sample.jsonl")

    assert all(q.supporting_se_numbers == [] for q in questions)
