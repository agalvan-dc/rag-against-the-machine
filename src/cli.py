"""Command-line interface.

Python Fire exposes one method per command. ``version``, ``inspect_chunks``,
``index``, ``stats``, ``show_chunk`` and ``search`` are implemented;
batch retrieval, generation, evaluation and ``serve`` are added in later
milestones.

The CLI only validates the surface, delegates to the indexing layer and
formats the result. It never writes index artifacts itself.

Used by: ``src.__main__`` and ``tests.test_cli``.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from src.chunking import MAX_CHUNK_SIZE
from src.config import DEFAULT_CORPUS_DIR, DEFAULT_INDEX_DIR
from src.indexing.indexer import Indexer
from src.indexing.inspection import (
    build_preview_report,
    find_chunk,
    format_chunk_detail,
    format_stored_index_summary,
)
from src.indexing.store import IndexStore
from src.models import MinimalSearchResults, StudentSearchResults
from src.pipeline import SearchPipeline
from src.retrieval import Retriever


class RagCLI:
    """Fire entry point for the RAG pipeline."""

    def version(self) -> str:
        """Print the project version."""
        from src import __version__

        return f"rag-against-the-machine {__version__}"

    def index(
        self,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
        workers: int | None = None,
    ) -> str:
        """Build the persisted index and return a readable summary.

        Args:
            max_chunk_size: Maximum characters per chunk, from 1 to 2000.
            corpus_dir: Root directory of the corpus.
            index_dir: Destination directory of the generation.
            workers: Processes used by ``prepare_corpus``. ``None`` lets the
                corpus size decide; ``1`` forces sequential processing.

        Returns:
            A summary with file/chunk counts, vocabulary, token count,
            elapsed time and fingerprint.

        Raises:
            FileNotFoundError: If the corpus does not exist.
            ValueError: If the configuration or the corpus is invalid.
            OSError: If the index cannot be written.
        """
        result = Indexer(
            corpus_dir,
            index_dir,
            max_chunk_size=max_chunk_size,
            workers=workers,
        ).index()

        return (
            f"Indexed {result.n_chunks} chunks from {result.n_files} files "
            f"under {result.index_dir.as_posix()} in "
            f"{result.elapsed_seconds:.2f}s\n"
            f"  terms:       {result.n_terms}\n"
            f"  tokens:      {result.n_tokens}\n"
            f"  fingerprint: {result.fingerprint}"
        )

    def stats(self, index_dir: str = DEFAULT_INDEX_DIR) -> str:
        """Load the index and return its manifest and corpus statistics.

        Args:
            index_dir: Directory that contains the index generation.

        Returns:
            A report with fingerprint, build configuration, files, chunks,
            chunk lengths, languages, BM25 parameters and frequent terms.

        Raises:
            FileNotFoundError: If no index exists in ``index_dir``.
            ValueError: If the manifest or an artifact is invalid.
        """
        loaded = IndexStore(index_dir).load()
        return "\n".join([
            f"Index: {Path(index_dir).expanduser().as_posix()}",
            format_stored_index_summary(loaded),
        ])

    def search(
        self,
        query: str,
        k: int = 5,
        index_dir: str = DEFAULT_INDEX_DIR,
        json: bool = False,
    ) -> str:
        """Search the index and format sources for the user or the evaluator.

        Args:
            query: Raw user question.
            k: Maximum number of sources to retrieve.
            index_dir: Directory that contains the index generation.
            json: Emit a ``StudentSearchResults`` document instead of plain
                text. A fresh ``question_id`` is generated for the single
                question.

        Returns:
            One ``path [first:last]`` line per source, ``\"(no results)\"``
            when nothing matched, or indented JSON when ``json=True``.

        Raises:
            ValueError: If ``k`` is negative.
            FileNotFoundError: If no index exists in ``index_dir``.
        """
        sources = Retriever(index_dir).search(query, k)
        if json:
            results = StudentSearchResults(
                search_results=[
                    MinimalSearchResults(
                        question_id=str(uuid4()),
                        question=query,
                        retrieved_sources=sources,
                    )
                ],
                k=k,
            )
            return results.model_dump_json(indent=2)
        if not sources:
            return "(no results)"
        return "\n".join(
            f"{source.file_path} "
            f"[{source.first_character_index}:{source.last_character_index}]"
            for source in sources
        )

    def search_dataset(
        self,
        dataset_path: str,
        *,
        k: int = 5,
        save_directory: str,
        index_dir: str = DEFAULT_INDEX_DIR,
        progress: bool = True,
    ) -> str:
        """Search a whole dataset and write ``StudentSearchResults`` JSON.

        Args:
            dataset_path: JSON file with a ``rag_questions`` list.
            k: Maximum number of sources per question. Zero is valid.
            save_directory: Directory where the result JSON is written.
            index_dir: Directory that contains the index generation.
            progress: Render a tqdm bar while iterating the dataset.

        Returns:
            A line reporting the path of the saved result file.

        Raises:
            ValueError: If ``k`` is negative or the dataset is invalid.
            FileNotFoundError: If the dataset or the index is missing.
            OSError: If the result cannot be written.
        """
        output = SearchPipeline(
            index_dir,
            k=k,
            progress=progress,
        ).run(dataset_path, save_directory)
        return f"Saved student_search_results to {output.as_posix()}"

    def show_chunk(
        self,
        chunk_id: str | None = None,
        path: str | None = None,
        offset: int | None = None,
        index_dir: str = DEFAULT_INDEX_DIR,
        raw: bool = False,
    ) -> str:
        """Return one stored chunk by identifier or by file and offset.

        Args:
            chunk_id: Stable ``chunk-...`` identifier.
            path: Exact logical corpus path stored in the index.
            offset: Character offset inside ``path``. When omitted, the first
                chunk of the file is returned.
            index_dir: Directory that contains the index generation.
            raw: Return only ``chunk.text`` when ``True``.

        Returns:
            The exact chunk text, optionally preceded by a metadata header.

        Raises:
            FileNotFoundError: If no index exists in ``index_dir``.
            ValueError: If the arguments are ambiguous, the chunk does not
                exist or the offset falls outside every chunk of the file.
        """
        loaded = IndexStore(index_dir).load()
        chunk = find_chunk(
            loaded.chunks,
            chunk_id=chunk_id,
            path=path,
            offset=offset,
        )
        return format_chunk_detail(chunk, raw=raw)

    def inspect_chunks(
        self,
        path: str,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        limit: int = 20,
        query: str | None = None,
        k: int = 5,
        max_files: int | None = None,
    ) -> str:
        """Print a visual report of the chunks produced for ``path``.

        Args:
            path: Corpus file or directory to inspect.
            max_chunk_size: Maximum characters per chunk, from 1 to 2000.
            limit: Maximum number of chunk rows displayed.
            query: Optional query used to show the in-memory BM25 ranking.
            k: Number of ranking results shown when ``query`` is provided.
            max_files: Optional directory file limit for quick previews.

        Returns:
            A plain-text report with spans, statistics and an optional
            BM25 ranking. Nothing is written to disk.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If ``max_chunk_size`` is outside ``1..2000``.
        """
        return build_preview_report(
            path,
            max_chunk_size=max_chunk_size,
            limit=limit,
            query=query,
            k=k,
            max_files=max_files,
        )
