"""Tests for local retrieval evaluation (recall@k with IoU matching).

These tests define the expected behavior of the evaluation module used for
fast local feedback. The official score is still produced by the moulinette;
this module must not import it.
"""

from __future__ import annotations

import pytest

from src.evaluation import (
    EvaluationReport,
    evaluate_retrieval,
    is_match,
    question_recall,
    span_iou,
)
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def source(path: str, first: int, last: int) -> MinimalSource:
    """Build a compact source for test fixtures."""
    return MinimalSource(
        file_path=path,
        first_character_index=first,
        last_character_index=last,
    )


def test_span_iou_identical_span_is_one() -> None:
    """The same file and same half-open range overlap perfectly."""
    a = source("data/raw/vllm-0.10.1/a.py", 10, 20)

    assert span_iou(a, a) == pytest.approx(1.0)


def test_span_iou_disjoint_span_is_zero() -> None:
    """Touching or separated ranges have no intersection."""
    a = source("data/raw/vllm-0.10.1/a.py", 0, 10)
    b = source("data/raw/vllm-0.10.1/a.py", 10, 20)

    assert span_iou(a, b) == pytest.approx(0.0)


def test_span_iou_partial_overlap() -> None:
    """Intersection-over-union uses the half-open character ranges."""
    a = source("data/raw/vllm-0.10.1/a.py", 0, 10)
    b = source("data/raw/vllm-0.10.1/a.py", 5, 15)

    assert span_iou(a, b) == pytest.approx(5 / 15)


def test_span_iou_different_file_is_zero() -> None:
    """Paths must match verbatim before overlap is considered."""
    a = source("data/raw/vllm-0.10.1/a.py", 0, 10)
    b = source("data/raw/vllm-0.10.1/b.py", 0, 10)

    assert span_iou(a, b) == pytest.approx(0.0)


def test_is_match_uses_default_threshold() -> None:
    """A tiny overlap below 0.05 does not count as a match."""
    gt = source("data/raw/vllm-0.10.1/a.py", 0, 100)
    barely = source("data/raw/vllm-0.10.1/a.py", 95, 200)
    enough = source("data/raw/vllm-0.10.1/a.py", 90, 200)

    assert span_iou(gt, barely) < 0.05
    assert not is_match(barely, gt)
    assert span_iou(gt, enough) >= 0.05
    assert is_match(enough, gt)


def test_question_recall_hits_when_relevant_source_is_in_top_k() -> None:
    """Recall is 1 when a matching source appears within the first k items."""
    gt = [source("data/raw/vllm-0.10.1/a.py", 0, 100)]
    retrieved = [
        source("data/raw/vllm-0.10.1/other.py", 0, 10),
        source("data/raw/vllm-0.10.1/a.py", 0, 100),
    ]

    recall, hits = question_recall(retrieved, gt, k=2)

    assert recall == pytest.approx(1.0)
    assert hits == 1


def test_question_recall_ignores_matches_after_k() -> None:
    """Only the top-k retrieved sources are eligible."""
    gt = [source("data/raw/vllm-0.10.1/a.py", 0, 100)]
    retrieved = [
        source("data/raw/vllm-0.10.1/other.py", 0, 10),
        source("data/raw/vllm-0.10.1/a.py", 0, 100),
    ]

    recall, hits = question_recall(retrieved, gt, k=1)

    assert recall == pytest.approx(0.0)
    assert hits == 0


def test_question_recall_with_multiple_ground_truth_sources() -> None:
    """A question can have several GT sources; count covered GT sources."""
    gt = [
        source("data/raw/vllm-0.10.1/a.py", 0, 100),
        source("data/raw/vllm-0.10.1/b.py", 0, 100),
    ]
    retrieved = [source("data/raw/vllm-0.10.1/a.py", 0, 100)]

    recall, hits = question_recall(retrieved, gt, k=5)

    assert hits == 1
    assert recall == pytest.approx(0.5)


def test_evaluate_retrieval_macro_average_and_report() -> None:
    """Macro-average is computed per question over matching question ids."""
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="first",
                retrieved_sources=[source("data/raw/vllm-0.10.1/a.py", 0, 100)],
            ),
            MinimalSearchResults(
                question_id="q2",
                question="second",
                retrieved_sources=[source("data/raw/vllm-0.10.1/nope.py", 0, 10)],
            ),
        ],
        k=5,
    )
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="first",
                sources=[source("data/raw/vllm-0.10.1/a.py", 10, 90)],
                answer="a",
            ),
            AnsweredQuestion(
                question_id="q2",
                question="second",
                sources=[source("data/raw/vllm-0.10.1/b.py", 0, 100)],
                answer="b",
            ),
        ]
    )

    report = evaluate_retrieval(student, dataset)

    assert isinstance(report, EvaluationReport)
    assert report.k == 5
    assert report.n_questions == 2
    assert report.recall_at_k == pytest.approx(0.5)
    assert [item.recall for item in report.questions] == [1.0, 0.0]


def test_evaluate_retrieval_respects_k_override() -> None:
    """An explicit k overrides the k stored in the student file."""
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="first",
                retrieved_sources=[
                    source("data/raw/vllm-0.10.1/nope.py", 0, 10),
                    source("data/raw/vllm-0.10.1/a.py", 0, 100),
                ],
            )
        ],
        k=5,
    )
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="first",
                sources=[source("data/raw/vllm-0.10.1/a.py", 0, 100)],
                answer="a",
            )
        ]
    )

    report = evaluate_retrieval(student, dataset, k=1)

    assert report.k == 1
    assert report.recall_at_k == pytest.approx(0.0)


def test_evaluate_retrieval_missing_ground_truth_id_raises() -> None:
    """A student result without matching ground truth is an explicit error."""
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="missing",
                question="first",
                retrieved_sources=[],
            )
        ],
        k=5,
    )
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="first",
                sources=[source("data/raw/vllm-0.10.1/a.py", 0, 100)],
                answer="a",
            )
        ]
    )

    with pytest.raises(ValueError, match="missing"):
        evaluate_retrieval(student, dataset)


def test_evaluate_retrieval_rejects_unanswered_dataset() -> None:
    """Evaluation needs ground-truth sources, not unanswered questions."""
    student = StudentSearchResults(search_results=[], k=5)
    dataset = RagDataset(
        rag_questions=[
            {
                "question_id": "q1",
                "question": "first",
            }
        ]
    )

    with pytest.raises(ValueError, match="ground-truth|answered|sources"):
        evaluate_retrieval(student, dataset)


def test_question_recall_k_zero_is_zero() -> None:
    """k=0 means no retrieved sources are considered."""
    gt = [source("data/raw/vllm-0.10.1/a.py", 0, 100)]
    retrieved = [source("data/raw/vllm-0.10.1/a.py", 0, 100)]

    recall, hits = question_recall(retrieved, gt, k=0)

    assert recall == pytest.approx(0.0)
    assert hits == 0
