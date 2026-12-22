"""Local retrieval metrics for iteration and tests.

Computes recall@k by matching a retrieved source against a ground-truth source
when both point to the same ``file_path`` verbatim and their half-open
character ranges overlap with IoU >= 0.05. Supports one or several
ground-truth sources per question and reports macro averages.

The official score is produced by the provided moulinette during the defense;
this module exists for fast local feedback and unit tests. Nothing in
``src/`` may import or execute the moulinette.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from src.utils.io import read_text

DEFAULT_IOU_THRESHOLD = 0.05


@dataclass(frozen=True, slots=True)
class QuestionScore:
    """Per-question retrieval score used in the evaluation report."""

    question_id: str
    question: str
    recall: float
    retrieved: int
    ground_truth: int
    hits: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Aggregate result of a local recall@k evaluation."""

    k: int
    iou_threshold: float
    n_questions: int
    recall_at_k: float
    questions: list[QuestionScore]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary of the report."""
        return {
            "k": self.k,
            "iou_threshold": self.iou_threshold,
            "n_questions": self.n_questions,
            "recall_at_k": self.recall_at_k,
            "questions": [asdict(question) for question in self.questions],
        }

    def format_text(self) -> str:
        """Return a human-readable summary for the CLI."""
        percent = self.recall_at_k * 100
        hit_questions = sum(1 for question in self.questions if question.hits > 0)
        miss_questions = [q for q in self.questions if q.recall == 0.0]
        perfect_questions = sum(1 for q in self.questions if q.recall >= 1.0)

        title = " Retrieval Evaluation Report "
        width = 62
        top = "╭" + "─" * width + "╮"
        mid = "├" + "─" * width + "┤"
        bot = "╰" + "─" * width + "╯"

        def row(label: str, value: str) -> str:
            content = f"  {label:<24} {value}"
            return "│" + content.ljust(width) + "│"

        lines: list[str] = [
            top,
            "│" + title.center(width) + "│",
            mid,
            row("Recall@k", f"{percent:6.2f}%   ({self.recall_at_k:.4f})"),
            row("k", str(self.k)),
            row("IoU threshold", f"{self.iou_threshold:.2f}"),
            row("Questions", str(self.n_questions)),
            row("Questions with hits", f"{hit_questions}/{self.n_questions}"),
            row("Perfect questions", f"{perfect_questions}/{self.n_questions}"),
            bot,
        ]

        if self.questions:
            lines.append("")
            lines.append("Per-question results")
            lines.append(
                "┌" + "─" * 20 + "┬" + "─" * 10
                + "┬" + "─" * 11 + "┬" + "─" * 11 + "┐"
            )
            lines.append(
                "│ "
                + "question_id".ljust(18)
                + " │ "
                + "recall".rjust(8)
                + " │ "
                + "hits/gt".rjust(9)
                + " │ "
                + "retrieved".rjust(9)
                + " │"
            )
            lines.append(
                "├" + "─" * 20 + "┼" + "─" * 10
                + "┼" + "─" * 11 + "┼" + "─" * 11 + "┤"
            )
            for question in self.questions:
                qid = question.question_id
                if len(qid) > 18:
                    qid = qid[:15] + "..."
                lines.append(
                    "│ "
                    + qid.ljust(18)
                    + " │ "
                    + f"{question.recall * 100:7.2f}%"
                    + " │ "
                    + f"{question.hits}/{question.ground_truth}".rjust(9)
                    + " │ "
                    + str(question.retrieved).rjust(9)
                    + " │"
                )
            lines.append(
                "└" + "─" * 20 + "┴" + "─" * 10
                + "┴" + "─" * 11 + "┴" + "─" * 11 + "┘"
            )

        if miss_questions:
            lines.append("")
            lines.append("Misses")
            for question in miss_questions[:10]:
                text = " ".join(question.question.split())
                if len(text) > 70:
                    text = text[:67] + "..."
                lines.append(f"  • {question.question_id}: {text}")
            if len(miss_questions) > 10:
                lines.append(f"  … and {len(miss_questions) - 10} more")

        return "\n".join(lines)


def _validate_span(source: MinimalSource) -> None:
    if not 0 <= source.first_character_index < source.last_character_index:
        raise ValueError(
            "Source span must satisfy 0 <= first < last, got "
            f"[{source.first_character_index}, {source.last_character_index}) "
            f"for {source.file_path!r}."
        )


def span_iou(a: MinimalSource, b: MinimalSource) -> float:
    """Compute IoU between two half-open source spans.

    The spans are comparable only when ``file_path`` is exactly the same.
    """
    _validate_span(a)
    _validate_span(b)
    if a.file_path != b.file_path:
        return 0.0

    inter = min(a.last_character_index, b.last_character_index) - max(
        a.first_character_index, b.first_character_index
    )
    inter = max(0, inter)
    len_a = a.last_character_index - a.first_character_index
    len_b = b.last_character_index - b.first_character_index
    union = len_a + len_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def is_match(
    retrieved: MinimalSource,
    ground_truth: MinimalSource,
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> bool:
    """Return True when a retrieved source matches a ground-truth source."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 (exclusive) and 1.")
    return span_iou(retrieved, ground_truth) >= iou_threshold


def question_recall(
    retrieved: list[MinimalSource],
    ground_truth: list[MinimalSource],
    *,
    k: int,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[float, int]:
    """Compute recall@k for one question.

    Returns:
        A tuple ``(recall, hits)`` where ``hits`` is the number of
        ground-truth sources covered by the top-k retrieved sources.
    """
    if k < 0:
        raise ValueError("k must be non-negative.")
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 (exclusive) and 1.")

    candidates = retrieved[:k]
    if not ground_truth:
        return 0.0, 0
    if not candidates:
        return 0.0, 0

    hits = 0
    for gt_source in ground_truth:
        if any(is_match(candidate, gt_source, iou_threshold=iou_threshold)
               for candidate in candidates):
            hits += 1
    recall = hits / len(ground_truth)
    return recall, hits


def _ground_truth_sources(dataset: RagDataset) -> dict[str, AnsweredQuestion]:
    answered: dict[str, AnsweredQuestion] = {}
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError(
                "Dataset must contain answered questions with ground-truth "
                "sources for evaluation."
            )
        answered[question.question_id] = question
    return answered


def evaluate_retrieval(
    student: StudentSearchResults,
    dataset: RagDataset,
    *,
    k: int | None = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> EvaluationReport:
    """Evaluate student retrieval results against an answered dataset.

    The comparison is keyed by ``question_id``. The default ``k`` comes from
    ``student.k`` unless explicitly overridden.
    """
    effective_k = student.k if k is None else k
    if effective_k < 0:
        raise ValueError("k must be non-negative.")
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 (exclusive) and 1.")

    ground_truth = _ground_truth_sources(dataset)
    scores: list[QuestionScore] = []
    for result in student.search_results:
        gt_question = ground_truth.get(result.question_id)
        if gt_question is None:
            raise ValueError(
                f"Missing ground-truth question for id {result.question_id!r}."
            )
        recall, hits = question_recall(
            result.retrieved_sources,
            gt_question.sources,
            k=effective_k,
            iou_threshold=iou_threshold,
        )
        scores.append(
            QuestionScore(
                question_id=result.question_id,
                question=result.question,
                recall=recall,
                retrieved=min(len(result.retrieved_sources), effective_k),
                ground_truth=len(gt_question.sources),
                hits=hits,
            )
        )

    recall_at_k = sum(score.recall for score in scores) / len(scores) if scores else 0.0
    return EvaluationReport(
        k=effective_k,
        iou_threshold=iou_threshold,
        n_questions=len(scores),
        recall_at_k=recall_at_k,
        questions=scores,
    )


def load_student_results(path: str | Path) -> StudentSearchResults:
    """Read and validate a ``StudentSearchResults`` JSON file."""
    source = Path(path).expanduser()
    try:
        return StudentSearchResults.model_validate_json(read_text(source))
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, OSError)):
            raise
        raise ValueError(
            f"Invalid student search results '{source.as_posix()}': {exc}"
        ) from exc


def load_answered_dataset(path: str | Path) -> RagDataset:
    """Read and validate an answered ``RagDataset`` JSON file."""
    source = Path(path).expanduser()
    try:
        dataset = RagDataset.model_validate_json(read_text(source))
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, OSError)):
            raise
        raise ValueError(
            f"Invalid dataset '{source.as_posix()}': {exc}"
        ) from exc
    _ground_truth_sources(dataset)
    return dataset
