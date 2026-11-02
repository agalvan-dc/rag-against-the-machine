"""Shared chunk model and span utilities.

Defines the immutable ``Chunk`` record used across indexing, retrieval and
generation: logical ``file_path``, half-open character span, original text,
language, symbol name, heading breadcrumb and the tokens used for scoring.
Also hosts the helpers that clamp spans, build sliding windows, convert line
and byte positions to character offsets and enforce the subject invariants:
``0 <= first < last <= len(text)`` and ``last - first <= max_chunk_size``.

The breadcrumb and path tokens enrich ``search_text`` only; they never alter
the stored span or the original text returned to the generator.

Used by: every chunker, ``src.indexing.indexer`` and ``src.retrieval``.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

MAX_CHUNK_SIZE = 2000
"""Hard upper bound for a chunk, matching the subject's context limit."""


def line_windows(
    text: str,
    max_size: int,
    overlap: int = 0,
    *,
    first: int = 0,
    last: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield line-aligned windows over a slice of text.

    The function prefers to end a window just after a newline so chunks do
    not cut a line in half. When no newline is available (for example a
    minified JSON file), it falls back to a character window.

    Args:
        text: Complete text to split.
        max_size: Maximum window length in characters.
        overlap: Characters shared by consecutive windows.
        first: Inclusive start offset of the range to cover.
        last: Exclusive end offset of the range. Defaults to ``len(text)``.

    Yields:
        Non-empty ``(first, last)`` half-open spans. Every window is at most
        ``max_size`` characters long and the last one reaches ``last``.

    Raises:
        ValueError: If ``max_size`` is less than 1, ``overlap`` is negative,
            or ``overlap`` is not smaller than ``max_size``.
    """
    if max_size < 1:
        raise ValueError("max_size must be at least 1.")
    if overlap < 0 or overlap >= max_size:
        raise ValueError("overlap must satisfy 0 <= overlap < max_size.")

    start = max(0, first)
    end_limit = len(text) if last is None else min(len(text), last)
    if start >= end_limit:
        return

    while start < end_limit:
        end = min(start + max_size, end_limit)
        if end < end_limit:
            cut = text.rfind("\n", start + max_size // 2, end)
            if cut != -1:
                end = cut + 1
        if end <= start:
            end = min(start + max_size, end_limit)
        yield start, end
        if end >= end_limit:
            break
        start = max(end - overlap, start + 1)


@dataclass(frozen=True)
class Chunk:
    """An immutable, validated fragment of a corpus file.

    The character span is half-open: ``original[first:last]`` must equal
    ``text``. ``chunk_id`` and ``length`` are derived automatically, so two
    identical fragments always receive the same identifier.

    Attributes:
        file_path: Logical corpus path, preserved verbatim.
        first: Inclusive start character offset in the original file.
        last: Exclusive end character offset in the original file.
        text: Exact original text covered by ``[first, last)``.
        lang: Content language: ``"python"``, ``"markdown"`` or ``"text"``.
        symbol: Optional function, class or constant name.
        breadcrumb: Optional heading path for documentation chunks.
        tf: Optional term frequencies used for scoring.
        chunk_id: Stable identifier derived from path, span, language and text.
        length: Number of characters in the chunk, equal to ``last - first``.
        max_chunk_size: Configured size limit used to validate this chunk.
    """

    file_path: str
    first: int
    last: int
    text: str
    lang: str = "text"
    symbol: str | None = None
    breadcrumb: str | None = None
    tf: Mapping[str, int] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )
    chunk_id: str = field(init=False)
    length: int = field(init=False)
    max_chunk_size: int = field(
        default=MAX_CHUNK_SIZE,
        compare=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Validate invariants and derive the identifier and length.

        Raises:
            ValueError: If any field is empty, out of range or contradictory.
        """
        if not self.file_path:
            raise ValueError("file_path cannot be empty.")
        if not self.lang:
            raise ValueError("lang cannot be empty.")
        if not 1 <= self.max_chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
            )
        if self.first < 0:
            raise ValueError("first must be non-negative.")
        if self.first >= self.last:
            raise ValueError("first must be smaller than last.")

        length = self.last - self.first
        if length > self.max_chunk_size:
            raise ValueError(
                f"Chunk length {length} exceeds max_chunk_size "
                f"{self.max_chunk_size}."
            )
        if len(self.text) != length:
            raise ValueError(
                "text length does not match the half-open span "
                f"[{self.first}, {self.last})."
            )

        frequencies = dict(self.tf)
        for term, count in frequencies.items():
            if not isinstance(term, str) or not term:
                raise ValueError("tf keys must be non-empty strings.")
            if not isinstance(count, int) or count < 0:
                raise ValueError("tf values must be non-negative integers.")
        object.__setattr__(self, "tf", MappingProxyType(frequencies))

        digest = hashlib.blake2b(digest_size=8)
        digest.update(self.file_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(self.first).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(self.last).encode("ascii"))
        digest.update(b"\0")
        digest.update(self.lang.encode("utf-8"))
        digest.update(b"\0")
        digest.update(self.text.encode("utf-8"))
        object.__setattr__(self, "chunk_id", f"chunk-{digest.hexdigest()}")
        object.__setattr__(self, "length", length)

    @classmethod
    def from_span(
        cls,
        original: str,
        *,
        file_path: str,
        first: int,
        last: int,
        lang: str = "text",
        symbol: str | None = None,
        breadcrumb: str | None = None,
        tf: Mapping[str, int] | None = None,
        max_chunk_size: int = MAX_CHUNK_SIZE,
    ) -> Chunk:
        """Build a chunk by slicing an original text.

        Args:
            original: Complete file text used to extract the span.
            file_path: Logical corpus path, preserved verbatim.
            first: Inclusive start character offset.
            last: Exclusive end character offset.
            lang: Content language.
            symbol: Optional function, class or constant name.
            breadcrumb: Optional heading path.
            tf: Optional term frequencies.
            max_chunk_size: Configured size limit for validation.

        Returns:
            A validated :class:`Chunk` whose ``text`` is exactly
            ``original[first:last]``.

        Raises:
            ValueError: If the span is not a valid non-empty range inside
                ``original``.
        """
        if not 0 <= first < last <= len(original):
            raise ValueError(
                f"Span [{first}, {last}) is outside the original text of "
                f"length {len(original)}."
            )
        return cls(
            file_path=file_path,
            first=first,
            last=last,
            text=original[first:last],
            lang=lang,
            symbol=symbol,
            breadcrumb=breadcrumb,
            tf=tf or {},
            max_chunk_size=max_chunk_size,
        )

    @property
    def search_text(self) -> str:
        """Return text enriched with path, symbol and breadcrumb metadata.

        The result is only used for tokenisation and scoring. It never changes
        ``text``, ``first`` or ``last``.
        """
        parts = [self.text, self.file_path]
        if self.symbol:
            parts.append(self.symbol)
        if self.breadcrumb:
            parts.append(self.breadcrumb)
        return "\n".join(parts)


class BaseChunker(ABC):
    """Base class for chunking strategies.

    Subclasses implement :meth:`chunk` and return :class:`Chunk` instances
    whose spans are exact and never exceed ``max_chunk_size``.

    Attributes:
        max_chunk_size: Maximum number of characters per emitted chunk.
    """

    def __init__(self, max_chunk_size: int = MAX_CHUNK_SIZE) -> None:
        """Validate and store the configured chunk size.

        Args:
            max_chunk_size: Maximum characters per chunk, from 1 to
                :data:`MAX_CHUNK_SIZE`.

        Raises:
            ValueError: If ``max_chunk_size`` is outside ``1..2000``.
        """
        if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
            )
        self.max_chunk_size = max_chunk_size

    @abstractmethod
    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Split text into validated chunks.

        Args:
            text: Complete original file text.
            file_path: Logical corpus path, preserved verbatim.

        Returns:
            Chunks whose ``text`` equals ``original[first:last]`` and whose
            length never exceeds ``max_chunk_size``.
        """
