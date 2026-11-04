"""Python code chunking based on the standard ``ast`` module.

Parses a Python file, walks top-level imports, constants, functions and
classes, keeps decorators inside the function/class span and groups small
adjacent nodes so chunks stay useful. Oversized classes are split by methods,
oversized functions by statements and oversized lines by a character window.
A ``SyntaxError`` falls back to overlapping line windows instead of dropping
the file.

Every emitted span is half-open over the original UTF-8 text and is validated
against ``max_chunk_size``. Used by ``src.indexing.indexer`` for ``.py`` files.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from dataclasses import dataclass

from src.chunking.base import (
    BaseChunker,
    Chunk,
    line_windows,
)
from src.utils.text import line_starts, pos_to_char

_PACK_TARGET = 1200
_FALLBACK_OVERLAP = 120

_NON_WHITESPACE_RE = re.compile(r"\S")
"""Find the first non-whitespace character with the regex engine."""


@dataclass(frozen=True)
class _Segment:
    """Internal candidate span before it becomes a :class:`Chunk`."""

    first: int
    last: int
    symbol: str | None = None
    mergeable: bool = True


class PythonChunker(BaseChunker):
    """Split Python source at AST boundaries.

    Top-level imports, constants and small definitions are packed together.
    A definition larger than ``max_chunk_size`` is split into a header and its
    methods or statements. Any remaining oversized range falls back to
    line-aligned windows. Invalid Python is chunked with the same fallback.
    """

    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Split Python source into exact, bounded chunks.

        Args:
            text: Complete original file text.
            file_path: Logical corpus path, preserved verbatim.

        Returns:
            Validated chunks in source order. Empty or whitespace-only files
            produce no chunks.
        """
        if not text.strip():
            return []

        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            fallback_segments = self._window_segments(
                text,
                0,
                len(text),
                symbol=None,
            )
            return self._to_chunks(text, file_path, fallback_segments)

        starts = line_starts(text)
        segments: list[_Segment] = []
        previous_end = 0
        for node in tree.body:
            node_first, node_last = self._node_span(text, starts, node)
            context_first = self._first_non_whitespace(
                text,
                previous_end,
                node_first,
            )
            segments.extend(
                self._segments_for_node(
                    text,
                    starts,
                    node,
                    context_first=context_first,
                )
            )
            previous_end = node_last

        trailing_start = self._first_non_whitespace(
            text,
            previous_end,
            len(text),
        )
        if trailing_start < len(text):
            segments.append(
                _Segment(trailing_start, len(text), None, True)
            )

        if not segments:
            segments = self._window_segments(
                text,
                0,
                len(text),
                symbol=None,
            )

        return self._to_chunks(
            text,
            file_path,
            self._merge_segments(segments),
        )

    def _segments_for_node(
        self,
        text: str,
        starts: list[int],
        node: ast.AST,
        *,
        fallback_symbol: str | None = None,
        mergeable: bool = True,
        context_first: int | None = None,
    ) -> list[_Segment]:
        """Return the candidate spans for one AST node.

        ``context_first`` may point before the node itself to include the
        comments or module header that introduce it. Whitespace-only gaps are
        never added because :meth:`_first_non_whitespace` skips them.
        """
        first, last = self._node_span(text, starts, node)
        if context_first is not None:
            first = min(first, context_first)
        if last <= first:
            return []

        symbol = self._node_symbol(node) or fallback_symbol
        if last - first <= self.max_chunk_size:
            return [_Segment(first, last, symbol, mergeable)]

        if isinstance(node, ast.ClassDef):
            return self._split_class(
                text,
                starts,
                node,
                first,
                last,
            )
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            return self._split_function(
                text,
                starts,
                node,
                first,
                last,
            )
        return self._window_segments(
            text,
            first,
            last,
            symbol=symbol,
        )

    def _split_class(
        self,
        text: str,
        starts: list[int],
        node: ast.ClassDef,
        first: int,
        last: int,
    ) -> list[_Segment]:
        """Split a large class into a header and its members."""
        if not node.body:
            return self._window_segments(
                text,
                first,
                last,
                symbol=node.name,
            )

        body_first, _ = self._node_span(text, starts, node.body[0])
        header = self._range_segments(
            text,
            first,
            min(body_first, last),
            symbol=node.name,
        )
        members = self._child_segments(
            text,
            starts,
            node.body,
            fallback_symbol=node.name,
            start=body_first,
        )
        members = self._merge_segments(members)
        return header + self._lock_segments(members)

    def _split_function(
        self,
        text: str,
        starts: list[int],
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        first: int,
        last: int,
    ) -> list[_Segment]:
        """Split a large function into a header and its statements."""
        if not node.body:
            return self._window_segments(
                text,
                first,
                last,
                symbol=node.name,
            )

        body_first, _ = self._node_span(text, starts, node.body[0])
        header = self._range_segments(
            text,
            first,
            min(body_first, last),
            symbol=node.name,
        )
        statements = self._child_segments(
            text,
            starts,
            node.body,
            fallback_symbol=node.name,
            start=body_first,
        )
        statements = self._merge_segments(statements)
        return header + self._lock_segments(statements)

    def _child_segments(
        self,
        text: str,
        starts: list[int],
        children: Iterable[ast.stmt],
        *,
        fallback_symbol: str | None,
        start: int,
    ) -> list[_Segment]:
        """Build child segments, attaching leading comments to each child."""
        segments: list[_Segment] = []
        previous_end = start
        for child in children:
            child_first, child_last = self._node_span(text, starts, child)
            context_first = self._first_non_whitespace(
                text,
                previous_end,
                child_first,
            )
            segments.extend(
                self._segments_for_node(
                    text,
                    starts,
                    child,
                    fallback_symbol=fallback_symbol,
                    context_first=context_first,
                )
            )
            previous_end = child_last
        return segments

    def _range_segments(
        self,
        text: str,
        first: int,
        last: int,
        *,
        symbol: str | None,
    ) -> list[_Segment]:
        """Emit one segment for a range, or windows when it is too large."""
        if last <= first:
            return []
        if last - first <= self.max_chunk_size:
            return [_Segment(first, last, symbol, False)]
        return self._window_segments(
            text,
            first,
            last,
            symbol=symbol,
        )

    def _window_segments(
        self,
        text: str,
        first: int,
        last: int,
        *,
        symbol: str | None,
    ) -> list[_Segment]:
        """Split an arbitrary range with line-aware windows."""
        return [
            _Segment(window_first, window_last, symbol, False)
            for window_first, window_last in line_windows(
                text,
                self.max_chunk_size,
                _FALLBACK_OVERLAP,
                first=first,
                last=last,
            )
            if text[window_first:window_last].strip()
        ]

    @staticmethod
    def _first_non_whitespace(
        text: str,
        start: int,
        stop: int,
    ) -> int:
        """Return the first non-whitespace offset in ``[start, stop)``.

        When the range is empty or entirely whitespace, ``stop`` is returned
        so callers can leave the node start untouched.
        """
        start = max(0, start)
        stop = min(len(text), stop)
        if start >= stop:
            return stop
        match = _NON_WHITESPACE_RE.search(text, start, stop)
        return match.start() if match is not None else stop

    @staticmethod
    def _node_span(
        text: str,
        starts: list[int],
        node: ast.AST,
    ) -> tuple[int, int]:
        """Return the half-open character span of an AST node.

        The span includes decorators, the newline that ends the node and a
        trailing inline comment. A comment is only kept when the rest of the
        line contains no more code, so semicolon-separated statements never
        overlap.
        """
        start_line = getattr(node, "lineno", 1)
        for decorator in getattr(node, "decorator_list", ()):
            start_line = min(start_line, decorator.lineno)

        first = starts[start_line - 1]
        end_line = getattr(node, "end_lineno", start_line)
        end_column = getattr(node, "end_col_offset", 0)
        last = pos_to_char(text, starts, end_line, end_column)

        line_end = text.find("\n", last)
        if line_end == -1:
            line_end = len(text)
        remainder = text[last:line_end]
        if not remainder.strip() or remainder.lstrip().startswith("#"):
            last = line_end + 1 if line_end < len(text) else line_end
        return first, last

    @staticmethod
    def _node_symbol(node: ast.AST) -> str | None:
        """Return the definition name for functions and classes."""
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            return node.name
        return None

    def _merge_segments(
        self,
        segments: list[_Segment],
    ) -> list[_Segment]:
        """Pack adjacent mergeable segments under the target size."""
        target = min(self.max_chunk_size, _PACK_TARGET)
        merged: list[_Segment] = []
        for segment in segments:
            if (
                merged
                and merged[-1].mergeable
                and segment.mergeable
                and segment.last - merged[-1].first <= target
            ):
                previous = merged[-1]
                symbol = (
                    previous.symbol
                    if previous.symbol == segment.symbol
                    else None
                )
                merged[-1] = _Segment(
                    previous.first,
                    segment.last,
                    symbol,
                    True,
                )
                continue
            merged.append(segment)
        return merged

    @staticmethod
    def _lock_segments(
        segments: list[_Segment],
    ) -> list[_Segment]:
        """Prevent split members from merging with the next top-level node."""
        return [
            _Segment(item.first, item.last, item.symbol, False)
            for item in segments
        ]

    def _to_chunks(
        self,
        text: str,
        file_path: str,
        segments: list[_Segment],
    ) -> list[Chunk]:
        """Convert validated segments into public chunks."""
        chunks: list[Chunk] = []
        for segment in segments:
            if not text[segment.first:segment.last].strip():
                continue
            chunks.append(
                Chunk.from_span(
                    text,
                    file_path=file_path,
                    first=segment.first,
                    last=segment.last,
                    lang="python",
                    symbol=segment.symbol,
                    max_chunk_size=self.max_chunk_size,
                )
            )
        return chunks
