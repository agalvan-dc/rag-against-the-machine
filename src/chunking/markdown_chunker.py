"""Markdown and documentation chunking.

Detects front matter, headings outside fenced code blocks and paragraph, list
and table boundaries, while maintaining a heading breadcrumb for scoring.
Sections are packed into chunks no larger than ``max_chunk_size``; oversized
paragraphs or sections are split with a character window. The breadcrumb is
stored in ``search_text`` only and never changes the original span.

Used by ``src.indexing.indexer`` for ``.md`` and other documentation-like
files. It must not treat a ``#`` inside a fenced code block as a heading.
"""

from __future__ import annotations

import re

from src.chunking.base import BaseChunker, Chunk, line_windows
from src.utils.text import line_starts

_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_SECTION_OVERLAP = 0


class MarkdownChunker(BaseChunker):
    """Split Markdown at headings and block boundaries.

    Each heading starts a section that keeps the nested heading path as a
    breadcrumb. Sections larger than ``max_chunk_size`` are split at blank
    lines, and a single oversized block falls back to a window.
    """

    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Split Markdown into exact, bounded chunks.

        Args:
            text: Complete original file text.
            file_path: Logical corpus path, preserved verbatim.

        Returns:
            Validated chunks in document order. Empty files produce no
            chunks.
        """
        if not text.strip():
            return []

        chunks: list[Chunk] = []
        for first, last, breadcrumb in self._sections(text):
            chunks.extend(
                self._chunk_section(
                    text,
                    file_path,
                    first,
                    last,
                    breadcrumb,
                )
            )
        return chunks

    def _sections(
        self,
        text: str,
    ) -> list[tuple[int, int, str]]:
        """Return section spans with their heading breadcrumb."""
        starts = line_starts(text)
        lines = text.splitlines(keepends=True)
        front_matter_end = self._front_matter_end(lines)
        headings = self._headings(lines, front_matter_end)

        if not headings:
            return [(0, len(text), "")]

        sections: list[tuple[int, int, str]] = []
        first_heading_start = starts[headings[0][0]]
        if first_heading_start > 0 and text[:first_heading_start].strip():
            sections.append((0, first_heading_start, ""))

        stack: list[tuple[int, str]] = []
        for index, (line_number, level, title) in enumerate(headings):
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            breadcrumb = " > ".join(item[1] for item in stack)
            first = starts[line_number]
            if index + 1 < len(headings):
                last = starts[headings[index + 1][0]]
            else:
                last = len(text)
            sections.append((first, last, breadcrumb))
        return sections

    @staticmethod
    def _front_matter_end(lines: list[str]) -> int:
        """Return the last line index of leading front matter, or -1."""
        if not lines or lines[0].strip() != "---":
            return -1
        for index in range(1, len(lines)):
            if lines[index].strip() in {"---", "..."}:
                return index
        return -1

    @staticmethod
    def _headings(
        lines: list[str],
        front_matter_end: int,
    ) -> list[tuple[int, int, str]]:
        """Collect ATX headings that are outside fences and front matter."""
        headings: list[tuple[int, int, str]] = []
        fence: str | None = None
        for index, raw_line in enumerate(lines):
            line = raw_line.rstrip("\r\n")
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)[0]
                if fence is None:
                    fence = marker
                elif marker == fence:
                    fence = None
                continue
            if fence is not None or index <= front_matter_end:
                continue
            heading = _HEADING_RE.match(line)
            if heading:
                level = len(heading.group(1))
                title = heading.group(2).strip()
                headings.append((index, level, title))
        return headings

    def _chunk_section(
        self,
        text: str,
        file_path: str,
        first: int,
        last: int,
        breadcrumb: str,
    ) -> list[Chunk]:
        """Chunk one section, splitting it when it exceeds the limit."""
        if last <= first:
            return []
        if last - first <= self.max_chunk_size:
            return [
                self._make_chunk(
                    text,
                    file_path,
                    first,
                    last,
                    breadcrumb,
                )
            ]

        blocks = self._block_spans(text, first, last)
        if not blocks:
            blocks = [(first, last)]

        windows: list[tuple[int, int]] = []
        current_first: int | None = None
        current_last = 0
        for block_first, block_last in blocks:
            if block_last - block_first > self.max_chunk_size:
                if current_first is not None:
                    windows.append((current_first, current_last))
                    current_first = None
                windows.extend(
                    line_windows(
                        text,
                        self.max_chunk_size,
                        _SECTION_OVERLAP,
                        first=block_first,
                        last=block_last,
                    )
                )
                continue
            if current_first is None:
                current_first = block_first
                current_last = block_last
            elif block_last - current_first <= self.max_chunk_size:
                current_last = block_last
            else:
                windows.append((current_first, current_last))
                current_first = block_first
                current_last = block_last
        if current_first is not None:
            windows.append((current_first, current_last))

        return [
            self._make_chunk(
                text,
                file_path,
                window_first,
                window_last,
                breadcrumb,
            )
            for window_first, window_last in windows
        ]

    @staticmethod
    def _block_spans(
        text: str,
        first: int,
        last: int,
    ) -> list[tuple[int, int]]:
        """Split a range at blank lines outside fenced code blocks."""
        sub_text = text[first:last]
        starts = line_starts(sub_text)
        lines = sub_text.splitlines(keepends=True)
        fence: str | None = None
        blocks: list[tuple[int, int]] = []
        block_start: int | None = None
        block_end = 0

        for index, raw_line in enumerate(lines):
            line = raw_line.rstrip("\r\n")
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)[0]
                if fence is None:
                    fence = marker
                elif marker == fence:
                    fence = None

            if not line.strip() and fence is None:
                if block_start is not None:
                    blocks.append(
                        (first + block_start, first + block_end)
                    )
                    block_start = None
                    block_end = 0
                continue

            line_start = starts[index]
            if block_start is None:
                block_start = line_start
            block_end = line_start + len(raw_line)

        if block_start is not None:
            blocks.append((first + block_start, first + block_end))
        return blocks

    def _make_chunk(
        self,
        text: str,
        file_path: str,
        first: int,
        last: int,
        breadcrumb: str,
    ) -> Chunk:
        """Build one Markdown chunk, skipping pure whitespace."""
        return Chunk.from_span(
            text,
            file_path=file_path,
            first=first,
            last=last,
            lang="markdown",
            breadcrumb=breadcrumb or None,
            max_chunk_size=self.max_chunk_size,
        )
