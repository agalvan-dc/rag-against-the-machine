"""Text and offset utilities.

Provides line-start tables, half-open span clamping, conversion from
``ast``'s UTF-8 byte columns to character columns, sliding windows with
overlap, Unicode normalisation and token-friendly splitting. These pure
functions are shared by every chunker and by the tokenizer, which is what
keeps spans exact across Unicode files.

Used by: ``src.chunking``, ``src.indexing.tokenizer`` and
``src.generation.context``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Sequence

_NEWLINE_RE = re.compile("\n")
"""Match line breaks with the C-level regex engine instead of a Python loop."""


def line_starts(text: str) -> list[int]:
    """Return the character offset where each line starts.

    The first offset is always ``0``. A trailing newline adds a final offset
    equal to ``len(text)``, which represents an empty virtual last line.

    Args:
        text: Text to inspect.

    Returns:
        Ascending character offsets, one per line.
    """
    starts = [0]
    starts.extend(match.end() for match in _NEWLINE_RE.finditer(text))
    return starts


def pos_to_char(
    text: str,
    starts: Sequence[int],
    lineno: int,
    byte_col: int,
) -> int:
    """Convert an AST line and UTF-8 byte column to a character offset.

    Python's :mod:`ast` reports ``col_offset`` as a UTF-8 byte offset, while
    spans are stored as character offsets. This function bridges the two and
    keeps non-ASCII files correct.

    Args:
        text: Complete file text.
        starts: Line starts produced by :func:`line_starts`.
        lineno: One-based line number, as reported by ``ast``.
        byte_col: Zero-based UTF-8 byte column within that line.

    Returns:
        Zero-based character offset in ``text``.

    Raises:
        ValueError: If ``lineno`` is outside the available line range.
    """
    if lineno < 1 or lineno > len(starts):
        raise ValueError(
            f"Line number {lineno} is outside the valid range "
            f"1..{len(starts)}."
        )

    line_start = starts[lineno - 1]
    if lineno < len(starts):
        line_end = starts[lineno]
    else:
        line_end = len(text)

    if byte_col <= 0:
        return line_start

    line = text[line_start:line_end]
    if line.isascii():
        # UTF-8 byte columns and character columns are identical for ASCII,
        # which is the common case for source files.
        if byte_col >= len(line):
            return line_end
        return line_start + byte_col

    encoded = line.encode("utf-8")
    if byte_col >= len(encoded):
        return line_end

    prefix = encoded[:byte_col]
    return line_start + len(prefix.decode("utf-8", errors="ignore"))


def clamp_span(
    text: str,
    first: int,
    last: int,
    max_size: int,
) -> tuple[int, int]:
    """Clamp a half-open span to the text and to a maximum length.

    When the requested range is too long, the start is preserved and the end
    is shortened. The result always satisfies
    ``0 <= first < last <= len(text)`` and ``last - first <= max_size``.

    Args:
        text: Complete file text.
        first: Requested inclusive start character offset.
        last: Requested exclusive end character offset.
        max_size: Maximum allowed ``last - first``.

    Returns:
        A valid ``(first, last)`` pair.

    Raises:
        ValueError: If ``max_size`` is less than 1 or ``text`` is empty.
    """
    if max_size < 1:
        raise ValueError("max_size must be at least 1.")
    length = len(text)
    if length == 0:
        raise ValueError("Cannot build a span for empty text.")

    first = max(0, min(first, length - 1))
    last = max(first + 1, min(last, length))
    if last - first > max_size:
        last = min(first + max_size, length)
    return first, last


def sliding_windows(
    text: str,
    max_size: int,
    overlap: int = 0,
) -> Iterator[tuple[int, int]]:
    """Yield overlapping half-open windows covering the whole text.

    Args:
        text: Text to split.
        max_size: Maximum window length in characters.
        overlap: Characters shared by consecutive windows.

    Yields:
        ``(first, last)`` pairs. Every window is non-empty, at most
        ``max_size`` characters long, and the sequence has no gaps. Empty text
        produces no windows.

    Raises:
        ValueError: If ``max_size`` is less than 1, ``overlap`` is negative,
            or ``overlap`` is not smaller than ``max_size``.
    """
    if max_size < 1:
        raise ValueError("max_size must be at least 1.")
    if overlap < 0 or overlap >= max_size:
        raise ValueError("overlap must satisfy 0 <= overlap < max_size.")

    length = len(text)
    if length == 0:
        return

    step = max_size - overlap
    first = 0
    while first < length:
        last = min(first + max_size, length)
        yield first, last
        if last >= length:
            break
        first += step


def normalize_unicode(text: str) -> str:
    """Apply NFKC normalisation without changing case.

    Case is preserved because the tokenizer needs capital letters to split
    identifiers such as ``Qwen3ForCausalLM``. The result is only used for
    search terms; stored spans must always use the original text.

    Args:
        text: Text to normalise.

    Returns:
        The NFKC-normalised text, which may have a different length.
    """
    if text.isascii():
        # NFKC is the identity for ASCII, and this check is much cheaper than
        # normalising every token of every chunk.
        return text
    return unicodedata.normalize("NFKC", text)
