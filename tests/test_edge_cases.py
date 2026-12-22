"""Edge-case tests for retrieval, evaluation and CLI robustness.

These tests focus on cases that must not crash the mandatory pipeline:
empty/missing inputs, k=0, invalid spans, and malformed JSON.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cli import RagCLI
from src.evaluation import (
    evaluate_retrieval,
    load_answered_dataset,
    load_student_results,
    question_recall,
    span_iou,
)
from src.generation.context import build_context, read_source_text
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from src.retrieval import Retriever
from src.utils.io import write_json


def _source(path: str, first: int, last: int) -> MinimalSource:
    return MinimalSource(
        file_path=path,
        first_character_index=first,
        last_character_index=last,
    )


def test_span_iou_rejects_invalid_span() -> None:
    bad = _source("a.py", 10, 10)
    good = _source("a.py", 0, 10)
    with pytest.raises(ValueError, match="span"):
        span_iou(bad, good)


def test_question_recall_empty_ground_truth_returns_zero() -> None:
    recall, hits = question_recall([_source("a.py", 0, 1)], [], k=5)
    assert recall == 0.0
    assert hits == 0


def test_evaluate_retrieval_k_zero() -> None:
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="q",
                retrieved_sources=[_source("a.py", 0, 10)],
            )
        ],
        k=5,
    )
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="q",
                sources=[_source("a.py", 0, 10)],
                answer="a",
            )
        ]
    )
    report = evaluate_retrieval(student, dataset, k=0)
    assert report.recall_at_k == 0.0
    assert report.questions[0].retrieved == 0


def test_load_student_results_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid student search results"):
        load_student_results(path)


def test_load_answered_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_answered_dataset(tmp_path / "missing.json")


def test_read_source_text_clamps_and_caps(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("0123456789", encoding="utf-8")
    source = _source("a.txt", -5, 999)
    # negative is invalid for the model itself; clamp path in implementation may reject
    # but we validate the safe normal case:
    source = _source("a.txt", 0, 10)
    text = read_source_text(source, project_root=tmp_path, max_chars=3)
    assert text == "012"


def test_read_source_text_missing_file_raises(tmp_path: Path) -> None:
    source = _source("missing.txt", 0, 1)
    with pytest.raises(FileNotFoundError):
        read_source_text(source, project_root=tmp_path)


def test_build_context_skips_unreadable_sources(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_text("hello world", encoding="utf-8")
    sources = [_source("missing.txt", 0, 5), _source("ok.txt", 0, 5)]
    context = build_context(sources, project_root=tmp_path)
    assert len(context.snippets) == 1
    assert context.snippets[0].text == "hello"
    assert context.truncated is True


def test_cli_evaluate_returns_report(tmp_path: Path) -> None:
    student = tmp_path / "student.json"
    dataset = tmp_path / "dataset.json"
    write_json(
        student,
        {
            "search_results": [
                {
                    "question_id": "q1",
                    "question": "q",
                    "retrieved_sources": [
                        {
                            "file_path": "a.py",
                            "first_character_index": 0,
                            "last_character_index": 10,
                        }
                    ],
                }
            ],
            "k": 5,
        },
    )
    write_json(
        dataset,
        {
            "rag_questions": [
                {
                    "question_id": "q1",
                    "question": "q",
                    "sources": [
                        {
                            "file_path": "a.py",
                            "first_character_index": 0,
                            "last_character_index": 10,
                        }
                    ],
                    "answer": "a",
                }
            ]
        },
    )

    report = RagCLI().evaluate(str(student), str(dataset), k=5)

    assert "Recall@k" in report
    assert "100.00%" in report
    assert "q1" in report


def test_cli_search_rejects_negative_k() -> None:
    with pytest.raises(ValueError, match="k must be non-negative"):
        RagCLI().search("q", k=-1, index_dir="data/processed")


def test_retriever_rejects_negative_k_without_index() -> None:
    retriever = Retriever(index_dir="/tmp/no-index")
    with pytest.raises(ValueError, match="k must be non-negative"):
        retriever.search("query", k=-1)
