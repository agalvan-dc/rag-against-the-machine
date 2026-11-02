"""Generic text and configuration chunking.

Covers non-Python, non-Markdown text files: ``.txt``, ``.rst``, ``.yaml``,
``.yml``, ``.toml``, ``.json``, ``.sh``, ``.cu``, ``.cuh``, ``.h``, ``.hpp``,
``.cpp``, ``.cmake`` and similar. Small files become a single chunk; larger
files use line windows with overlap, and minified JSON falls back to a
character window. Unsupported or binary files are skipped by the walker
before reaching this chunker.

This is the fallback strategy selected by the indexer when a file is neither
Python nor Markdown. All spans remain exact and bounded by ``max_chunk_size``.
"""

from __future__ import annotations

from src.chunking.base import BaseChunker, Chunk, line_windows

_WINDOW_OVERLAP = 120


class TextChunker(BaseChunker):
    """Split plain text and configuration files with overlapping windows."""

    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Split text into exact, bounded chunks.

        Args:
            text: Complete original file text.
            file_path: Logical corpus path, preserved verbatim.

        Returns:
            One chunk when the file fits, otherwise line-aware windows with
            overlap. Empty or whitespace-only files produce no chunks.
        """
        if not text.strip():
            return []

        if len(text) <= self.max_chunk_size:
            windows = [(0, len(text))]
        else:
            windows = list(
                line_windows(
                    text,
                    self.max_chunk_size,
                    _WINDOW_OVERLAP,
                )
            )

        return [
            Chunk.from_span(
                text,
                file_path=file_path,
                first=first,
                last=last,
                lang="text",
                max_chunk_size=self.max_chunk_size,
            )
            for first, last in windows
            if text[first:last].strip()
        ]
