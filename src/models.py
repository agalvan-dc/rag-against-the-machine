"""Pydantic models exchanged between the pipeline stages.

The classes mirror the contracts from the subject (Chapter VI.4). They are the
single source of truth for the JSON written by ``search_dataset`` and
``answer_dataset`` and read by ``evaluate``: changing a field here changes the
on-disk format, so keep them in sync with the specification.
"""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A character range inside a file of the indexed corpus.

    The range is half-open: ``text[first_character_index:last_character_index]``
    reconstructs the chunk exactly. ``file_path`` is relative to the project
    root and keeps the ``data/raw/...`` prefix verbatim.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without ground-truth sources."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its ground-truth sources and reference answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of answered or unanswered questions.

    The union order matters: :class:`AnsweredQuestion` is tried first, so a
    question without ``sources``/``answer`` falls back to
    :class:`UnansweredQuestion`.
    """

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The retrieval result for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """A retrieval result plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """The JSON written by the ``search_dataset`` command."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """The JSON written by the ``answer_dataset`` command."""

    search_results: list[MinimalAnswer]
    k: int
