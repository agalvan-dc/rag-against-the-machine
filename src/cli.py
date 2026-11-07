"""Command-line interface.

Python Fire exposes one method per command. ``version``, ``inspect_chunks``,
``index``, ``stats`` and ``show_chunk`` are implemented; retrieval, generation,
evaluation and ``serve`` are added in later milestones.

The CLI only validates the surface, delegates to the indexing layer and
formats the result. It never writes index artifacts itself.

Used by: ``src.__main__`` and ``tests.test_cli``.
"""

from __future__ import annotations

from pathlib import Path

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
