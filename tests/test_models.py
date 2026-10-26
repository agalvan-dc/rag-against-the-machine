"""Tests for the pydantic contracts and their JSON round-trips."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)


def test_minimal_source_round_trip() -> None:
    """A source survives a JSON round-trip unchanged."""
    source = MinimalSource(
        file_path="data/raw/vllm-0.10.1/docs/features/lora.md",
        first_character_index=10,
        last_character_index=42,
    )
    assert MinimalSource.model_validate_json(source.model_dump_json()) == source


def test_unanswered_question_generates_uuid() -> None:
    """The default question_id is a non-empty UUID."""
    question = UnansweredQuestion(question="What is vLLM?")
    assert question.question_id
    assert question.question_id != UnansweredQuestion(question="x").question_id


def test_answered_question_inherits_id() -> None:
    """An answered question keeps the inherited fields and adds the answer."""
    answered = AnsweredQuestion(
        question_id="q1",
        question="What is vLLM?",
        sources=[
            MinimalSource(
                file_path="data/raw/vllm-0.10.1/README.md",
                first_character_index=0,
                last_character_index=10,
            )
        ],
        answer="A serving engine.",
    )
    assert isinstance(answered, UnansweredQuestion)
    assert answered.sources[0].last_character_index == 10


def test_rag_dataset_prefers_answered_union_member() -> None:
    """Answered questions validate as AnsweredQuestion and unanswered as Unanswered."""
    payload = {
        "rag_questions": [
            {
                "question_id": "a",
                "question": "q",
                "sources": [
                    {
                        "file_path": "data/raw/vllm-0.10.1/README.md",
                        "first_character_index": 0,
                        "last_character_index": 5,
                    }
                ],
                "answer": "yes",
            },
            {"question_id": "b", "question": "q"},
        ]
    }
    dataset = RagDataset.model_validate(payload)
    assert isinstance(dataset.rag_questions[0], AnsweredQuestion)
    assert isinstance(dataset.rag_questions[1], UnansweredQuestion)


def test_rag_dataset_ignores_extra_fields() -> None:
    """Unknown dataset fields (difficulty, is_valid) do not break validation."""
    payload = {
        "rag_questions": [
            {
                "question_id": "a",
                "question": "q",
                "difficulty": "synthetic",
                "is_valid": True,
            }
        ]
    }
    assert len(RagDataset.model_validate(payload).rag_questions) == 1


def test_answered_question_requires_sources_and_answer() -> None:
    """A payload missing the answered fields is rejected."""
    with pytest.raises(ValidationError):
        AnsweredQuestion.model_validate({"question": "q"})


def test_student_search_results_json_shape() -> None:
    """The search output has exactly the specified top-level keys."""
    results = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What is vLLM?",
                retrieved_sources=[
                    MinimalSource(
                        file_path="data/raw/vllm-0.10.1/README.md",
                        first_character_index=0,
                        last_character_index=10,
                    )
                ],
            )
        ],
        k=5,
    )
    payload = json.loads(results.model_dump_json())
    assert set(payload) == {"search_results", "k"}
    assert set(payload["search_results"][0]) == {
        "question_id",
        "question",
        "retrieved_sources",
    }


def test_student_search_results_and_answer_json_shape() -> None:
    """The answer output adds the answer field to each result."""
    answer = MinimalAnswer(
        question_id="q1",
        question="What is vLLM?",
        retrieved_sources=[],
        answer="A serving engine.",
    )
    results = StudentSearchResultsAndAnswer(search_results=[answer], k=0)
    payload = json.loads(results.model_dump_json())
    assert payload["k"] == 0
    assert set(payload["search_results"][0]) == {
        "question_id",
        "question",
        "retrieved_sources",
        "answer",
    }
    assert StudentSearchResultsAndAnswer.model_validate(payload) == results
