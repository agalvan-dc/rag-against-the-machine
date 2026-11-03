"""Command-line interface.

The real commands (index, search, search_dataset, answer, answer_dataset,
evaluate and serve) are implemented in the milestones defined in PLANNING.md.
``version`` and ``inspect_chunks`` already work: the latter chunks a file or
directory in memory and prints spans, statistics and an optional BM25 ranking
so the indexing stage can be inspected before retrieval exists.
"""

from __future__ import annotations

from src.chunking import MAX_CHUNK_SIZE
from src.indexing.inspection import build_preview_report


class RagCLI:
    """Fire entry point for the RAG pipeline."""

    def version(self) -> str:
        """Print the project version."""
        from src import __version__

        return f"rag-against-the-machine {__version__}"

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
