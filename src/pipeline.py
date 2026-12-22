"""High-level pipelines that glue the RAG stages together.

Implements the batch workflow behind the CLI command ``search_dataset``:
load a dataset, reuse one persisted index for every question, iterate with
tqdm and write the exact ``StudentSearchResults`` JSON contract to the
requested directory.

It also provides evaluation and answer-dataset orchestration used by the CLI.
Per-question errors are isolated where possible so one malformed row never
aborts a whole batch.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm

from src.config import DEFAULT_INDEX_DIR
from src.evaluation import (
    EvaluationReport,
    evaluate_retrieval,
    load_answered_dataset,
    load_student_results,
)
from src.generation.llm import QwenGenerator
from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from src.retrieval import Retriever
from src.retrieval.retriever import DEFAULT_SEMANTIC_MODEL
from src.utils.io import read_text, write_json

Question = AnsweredQuestion | UnansweredQuestion


class SearchPipeline:
    """Batch retrieval over a dataset of answered or unanswered questions.

    The index is loaded lazily by the single :class:`Retriever` instance, so a
    batch of 200 questions pays the decompression cost only once. Questions
    keep their original ``question_id``: this layer never invents one.

    Attributes:
        index_dir: Directory holding the persisted index generation.
        k: Maximum number of sources emitted per question. Zero is valid.
        progress: Whether to render the tqdm progress bar.
        retriever: Shared retriever; public so tests can inject one built
            with :meth:`Retriever.from_loaded`.
    """

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        *,
        k: int = 5,
        progress: bool = True,
        semantic_weight: float = 0.0,
        semantic_model: str = DEFAULT_SEMANTIC_MODEL,
    ) -> None:
        """Validate the configuration without touching the index.

        Args:
            index_dir: Directory that contains the index generation.
            k: Maximum sources per question. ``0`` writes empty source lists.
            progress: Render a tqdm bar while iterating the dataset.
            semantic_weight: Optional cosine rerank weight; ``0`` keeps the
                pure lexical default.
            semantic_model: Embedding model used when ``semantic_weight > 0``.

        Raises:
            ValueError: If ``k`` is negative or ``semantic_weight`` is invalid.
        """
        if k < 0:
            raise ValueError("k must be non-negative.")
        self.index_dir = Path(index_dir).expanduser()
        self.k = k
        self.progress = progress
        self.retriever = Retriever(
            self.index_dir,
            semantic_weight=semantic_weight,
            semantic_model=semantic_model,
        )

    def run(
        self,
        dataset_path: str | Path,
        save_directory: str | Path,
    ) -> Path:
        """Search every question and write a validated JSON result.

        Args:
            dataset_path: JSON dataset with a ``rag_questions`` list.
            save_directory: Destination directory for the result file.

        Returns:
            Path of the written ``<dataset_basename>.json`` file.

        Raises:
            ValueError: If the dataset is invalid or ``k`` was negative.
            FileNotFoundError: If the dataset or the index is missing.
            OSError: If the result cannot be written.
        """
        dataset = self._load_dataset(dataset_path)
        results: list[MinimalSearchResults] = []
        questions = tqdm(
            dataset.rag_questions,
            desc="search_dataset",
            unit="q",
            disable=not self.progress,
        )
        with questions as bar:
            for question in bar:
                results.append(self._search_question(question))
        payload = StudentSearchResults(search_results=results, k=self.k)
        return self._write(payload, dataset_path, save_directory)

    def _load_dataset(self, dataset_path: str | Path) -> RagDataset:
        """Validate the input JSON before touching the index or outputs."""
        source = Path(dataset_path).expanduser()
        try:
            return RagDataset.model_validate_json(read_text(source))
        except ValueError as exc:
            raise ValueError(
                f"Invalid dataset '{source.as_posix()}': {exc}"
            ) from exc

    def _search_question(self, question: Question) -> MinimalSearchResults:
        """Retrieve one question, preserving its id and isolating errors."""
        try:
            sources = self.retriever.search(question.question, k=self.k)
        except ValueError as exc:
            print(
                f"warning: skipping question {question.question_id}: {exc}",
                file=sys.stderr,
            )
            sources = []
        return MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
        )

    def _output_path(
        self,
        dataset_path: str | Path,
        save_directory: str | Path,
    ) -> Path:
        """Derive the result filename from the dataset basename."""
        return Path(save_directory).expanduser() / (
            f"{Path(dataset_path).stem}.json"
        )

    def _write(
        self,
        payload: StudentSearchResults,
        dataset_path: str | Path,
        save_directory: str | Path,
    ) -> Path:
        """Validate the JSON round-trip and write it atomically."""
        StudentSearchResults.model_validate_json(payload.model_dump_json())
        target = self._output_path(dataset_path, save_directory)
        return write_json(target, payload.model_dump(mode="json"))


class EvaluatePipeline:
    """Evaluate local retrieval quality from precomputed search results.

    This pipeline exists only for local feedback and tests. It must never
    import or execute the moulinette.

    Attributes:
        k: Optional recall cutoff override. ``None`` means "use student.k".
        iou_threshold: Minimum IoU for a retrieved source to match ground truth.
    """

    def __init__(
        self,
        *,
        k: int | None = None,
        iou_threshold: float = 0.05,
    ) -> None:
        """Store evaluation settings without reading any file."""
        if k is not None and k < 0:
            raise ValueError("k must be non-negative.")
        if not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be between 0 (exclusive) and 1.")
        self.k = k
        self.iou_threshold = iou_threshold

    def run(
        self,
        student_search_results_path: str | Path,
        dataset_path: str | Path,
    ) -> EvaluationReport:
        """Load inputs, compute recall@k and return an evaluation report.

        Args:
            student_search_results_path: JSON produced by ``search_dataset``.
            dataset_path: Answered dataset JSON with ground-truth sources.

        Returns:
            An ``EvaluationReport`` (or equivalent report object) with
            per-question scores and the macro-average recall@k.

        Raises:
            ValueError: If inputs are invalid, ids are missing, or the dataset
                has no ground-truth sources.
            FileNotFoundError: If an input file does not exist.
            OSError: If an input file cannot be read.
        """
        student = load_student_results(student_search_results_path)
        dataset = load_answered_dataset(dataset_path)
        return evaluate_retrieval(
            student,
            dataset,
            k=self.k,
            iou_threshold=self.iou_threshold,
        )


class AnswerPipeline:
    """Generate grounded answers for a batch of search results.

    Reuses one model instance across the batch. Each question is answered from
    its retrieved sources only; the ground-truth answer is never read.

    Attributes:
        index_dir: Directory holding the persisted index generation.
        progress: Whether to render a tqdm progress bar.
    """

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        *,
        progress: bool = True,
        project_root: str | Path = ".",
    ) -> None:
        """Store configuration without loading the model or the index."""
        self.index_dir = Path(index_dir).expanduser()
        self.progress = progress
        self.project_root = Path(project_root).expanduser()
        self.generator = QwenGenerator()

    def run(
        self,
        student_search_results_path: str | Path,
        save_directory: str | Path,
    ) -> Path:
        """Generate answers and write ``StudentSearchResultsAndAnswer`` JSON.

        Args:
            student_search_results_path: JSON produced by ``search_dataset``.
            save_directory: Directory where the result JSON is written.

        Returns:
            Path of the written ``<dataset_basename>.json`` file.

        Raises:
            ValueError: If the input JSON is invalid.
            FileNotFoundError: If the input or index is missing.
            OSError: If the model, corpus files, or output cannot be read/written.
        """
        student = load_student_results(student_search_results_path)
        answers: list[MinimalAnswer] = []

        questions = tqdm(
            student.search_results,
            desc="answer_dataset",
            unit="q",
            disable=not self.progress,
        )
        with questions as bar:
            for result in bar:
                answers.append(self._answer_one(result))

        payload = StudentSearchResultsAndAnswer(search_results=answers, k=student.k)
        return self._write(payload, student_search_results_path, save_directory)

    def _answer_one(self, result: MinimalSearchResults) -> MinimalAnswer:
        try:
            answer = self.generator.answer(
                result.question,
                result.retrieved_sources,
                project_root=self.project_root,
            )
        except Exception as exc:
            print(
                f"warning: failed to answer question {result.question_id}: {exc}",
                file=sys.stderr,
            )
            answer = (
                "I could not generate an answer for this question because the "
                "generation step failed."
            )

        return MinimalAnswer(
            question_id=result.question_id,
            question=result.question,
            retrieved_sources=result.retrieved_sources,
            answer=answer,
        )

    def _output_path(
        self,
        student_search_results_path: str | Path,
        save_directory: str | Path,
    ) -> Path:
        return Path(save_directory).expanduser() / (
            f"{Path(student_search_results_path).stem}.json"
        )

    def _write(
        self,
        payload: StudentSearchResultsAndAnswer,
        student_search_results_path: str | Path,
        save_directory: str | Path,
    ) -> Path:
        StudentSearchResultsAndAnswer.model_validate_json(payload.model_dump_json())
        target = self._output_path(student_search_results_path, save_directory)
        return write_json(target, payload.model_dump(mode="json"))
