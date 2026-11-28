"""High-level pipelines that glue the RAG stages together.

Implements the batch workflow behind the CLI command ``search_dataset``:
load a dataset, reuse one persisted index for every question, iterate with
tqdm and write the exact ``StudentSearchResults`` JSON contract to the
requested directory.

The remaining workflows are still planned here:
- ``run_answer_dataset``: search results -> context -> Qwen3 -> JSON output.
- ``run_evaluate``: student results + ground truth -> local recall@k.
- Per-question error isolation so one malformed row never aborts the batch.

Used by: ``src.cli``. It must never import or invoke the moulinette.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm

from src.config import DEFAULT_INDEX_DIR
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from src.retrieval import Retriever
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
    ) -> None:
        """Validate the configuration without touching the index.

        Args:
            index_dir: Directory that contains the index generation.
            k: Maximum sources per question. ``0`` writes empty source lists.
            progress: Render a tqdm bar while iterating the dataset.

        Raises:
            ValueError: If ``k`` is negative.
        """
        if k < 0:
            raise ValueError("k must be non-negative.")
        self.index_dir = Path(index_dir).expanduser()
        self.k = k
        self.progress = progress
        self.retriever = Retriever(self.index_dir)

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
