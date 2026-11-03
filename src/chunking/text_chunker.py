"""Generic text and configuration chunking.

Covers non-Python, non-Markdown text files: ``.txt``, ``.rst``, ``.yaml``,
``.yml``, ``.toml``, ``.json``, ``.sh``, ``.cu``, ``.cuh``, ``.h``, ``.hpp``,
``.cpp``, ``.cmake`` and similar. Small files become a single chunk; larger
files are packed paragraph by paragraph, where a paragraph is a run of
non-blank lines. Blank-line separators are preferred over mid-paragraph cuts.
A paragraph larger than ``max_chunk_size`` falls back to line windows with
overlap, and minified JSON falls back to a character window.

This is the fallback strategy selected by the indexer when a file is neither
Python nor Markdown. All spans remain exact and bounded by ``max_chunk_size``.
"""

from __future__ import annotations

from src.chunking.base import BaseChunker, Chunk, line_windows
from src.utils.text import line_starts

_WINDOW_OVERLAP = 120
"""Characters shared by windows when one paragraph is too large."""


class TextChunker(BaseChunker):
    """Split text and configuration files at paragraphs before windows."""

    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Split text into exact, bounded chunks.

        Args:
            text: Complete original file text.
            file_path: Logical corpus path, preserved verbatim.

        Returns:
            One chunk when the file fits, otherwise paragraph-packed chunks.
            A single oversized paragraph is split into overlapping line
            windows. Empty or whitespace-only files produce no chunks.
        """
        if not text.strip():
            return []

        if len(text) <= self.max_chunk_size:
            windows = [(0, len(text))]
        else:
            windows = self._pack_paragraphs(text)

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

    def _pack_paragraphs(self, text: str) -> list[tuple[int, int]]:
        """Pack whole paragraphs into chunks up to ``max_chunk_size``.

        A paragraph is a maximal run of non-blank lines. Blank lines between
        paragraphs are left out of the emitted spans; they contain no search
        terms and keeping them would only waste the character budget.
        """
        windows: list[tuple[int, int]] = []
        current_first: int | None = None
        current_last = 0

        for first, last in self._paragraph_spans(text):
            if last - first > self.max_chunk_size:
                if current_first is not None:
                    windows.append((current_first, current_last))
                    current_first = None
                windows.extend(
                    line_windows(
                        text,
                        self.max_chunk_size,
                        _WINDOW_OVERLAP,
                        first=first,
                        last=last,
                    )
                )
                continue

            if current_first is None:
                current_first = first
                current_last = last
            elif last - current_first <= self.max_chunk_size:
                current_last = last
            else:
                windows.append((current_first, current_last))
                current_first = first
                current_last = last

        if current_first is not None:
            windows.append((current_first, current_last))
        return windows

    @staticmethod
    def _paragraph_spans(text: str) -> list[tuple[int, int]]:
        """Return spans for maximal runs of non-blank lines."""
        starts = line_starts(text)
        lines = text.splitlines(keepends=True)
        paragraphs: list[tuple[int, int]] = []
        paragraph_start: int | None = None
        paragraph_end = 0

        for index, raw_line in enumerate(lines):
            if not raw_line.strip():
                if paragraph_start is not None:
                    paragraphs.append((paragraph_start, paragraph_end))
                    paragraph_start = None
                    paragraph_end = 0
                continue

            line_start = starts[index]
            if paragraph_start is None:
                paragraph_start = line_start
            paragraph_end = line_start + len(raw_line)

        if paragraph_start is not None:
            paragraphs.append((paragraph_start, paragraph_end))
        return paragraphs
