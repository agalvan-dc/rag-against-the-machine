"""Tests for text and offset utilities."""

from __future__ import annotations

import ast

import pytest

from src.utils.text import (
    clamp_span,
    line_starts,
    normalize_unicode,
    pos_to_char,
    sliding_windows,
)


def _byte_column(text: str, character_index: int) -> int:
    """Return the UTF-8 byte offset of a character index."""
    return len(text[:character_index].encode("utf-8"))


def test_line_starts_empty_text() -> None:
    """An empty file still has a first line at offset zero."""
    assert line_starts("") == [0]


def test_line_starts_without_trailing_newline() -> None:
    """The last line without a newline has a single start offset."""
    assert line_starts("alpha\nbeta") == [0, 6]


def test_line_starts_with_trailing_newline() -> None:
    """A trailing newline adds the virtual start of an empty last line."""
    assert line_starts("alpha\nbeta\n") == [0, 6, 11]


def test_pos_to_char_ascii() -> None:
    """An ASCII byte column equals its character column."""
    text = "first\nsecond line\n"
    starts = line_starts(text)
    assert pos_to_char(text, starts, 2, 7) == text.index("line")


def test_pos_to_char_with_accent() -> None:
    """A byte column after an accented character is converted correctly."""
    text = 'x = "é"; target = 1\nnext\n'
    starts = line_starts(text)
    character_index = text.index("target")
    byte_column = _byte_column(text, character_index)
    assert byte_column != character_index
    assert pos_to_char(text, starts, 1, byte_column) == character_index


def test_pos_to_char_with_emoji() -> None:
    """A byte column after an emoji is converted correctly."""
    text = 'x = "😀"; target = 1\n'
    starts = line_starts(text)
    character_index = text.index("target")
    byte_column = _byte_column(text, character_index)
    assert pos_to_char(text, starts, 1, byte_column) == character_index


def test_pos_to_char_at_line_end() -> None:
    """A column at the encoded line end maps to the next line start."""
    text = "alpha\nbeta"
    starts = line_starts(text)
    assert pos_to_char(text, starts, 1, 5) == 5
    assert pos_to_char(text, starts, 1, 500) == 6


def test_pos_to_char_negative_column_starts_at_line() -> None:
    """A negative byte column is clamped to the line start."""
    text = "alpha\nbeta"
    assert pos_to_char(text, line_starts(text), 2, -3) == 6


def test_pos_to_char_rejects_invalid_line() -> None:
    """A line number outside the file raises a clear error."""
    text = "alpha\nbeta"
    with pytest.raises(ValueError, match="outside the valid range"):
        pos_to_char(text, line_starts(text), 0, 0)
    with pytest.raises(ValueError, match="outside the valid range"):
        pos_to_char(text, line_starts(text), 3, 0)


def test_pos_to_char_matches_ast_offsets() -> None:
    """An AST function position points at the ``def`` keyword."""
    source = 'x = "é"\n\ndef target():\n    pass\n'
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
    )
    character_index = pos_to_char(
        source,
        line_starts(source),
        function.lineno,
        function.col_offset,
    )
    assert source[character_index:].startswith("def target")


def test_clamp_span_keeps_valid_range() -> None:
    """A range already inside the text is returned unchanged."""
    assert clamp_span("abcdef", 1, 4, 10) == (1, 4)


def test_clamp_span_recovers_negative_and_inverted_ranges() -> None:
    """Invalid boundaries are moved to the nearest valid position."""
    assert clamp_span("abcdef", -3, 2, 10) == (0, 2)
    assert clamp_span("abcdef", 4, 1, 10) == (4, 5)
    assert clamp_span("abcdef", 10, 20, 10) == (5, 6)


def test_clamp_span_enforces_maximum_size() -> None:
    """An oversized range keeps its start and shortens its end."""
    assert clamp_span("abcdef", 1, 6, 3) == (1, 4)
    assert clamp_span("abcdef", 0, 6, 2000) == (0, 6)


def test_clamp_span_rejects_invalid_configuration() -> None:
    """Empty text and non-positive sizes cannot produce a chunk."""
    with pytest.raises(ValueError, match="max_size"):
        clamp_span("abcdef", 0, 2, 0)
    with pytest.raises(ValueError, match="empty text"):
        clamp_span("", 0, 1, 10)


def test_sliding_windows_cover_text_with_overlap() -> None:
    """Overlapping windows cover the entire text without gaps."""
    windows = list(sliding_windows("abcdefghij", 4, 1))
    assert windows == [(0, 4), (3, 7), (6, 10)]
    assert all(end - start <= 4 for start, end in windows)
    assert windows[-1][1] == 10
    assert all(
        current[0] <= previous[1]
        for previous, current in zip(windows, windows[1:])
    )


def test_sliding_windows_without_overlap() -> None:
    """Consecutive windows start exactly where the previous one ends."""
    assert list(sliding_windows("abcdefghij", 4)) == [
        (0, 4),
        (4, 8),
        (8, 10),
    ]


def test_sliding_windows_empty_text() -> None:
    """Empty text produces no windows."""
    assert list(sliding_windows("", 4)) == []


def test_sliding_windows_rejects_invalid_parameters() -> None:
    """A non-positive size or an impossible overlap is rejected."""
    with pytest.raises(ValueError, match="max_size"):
        list(sliding_windows("abc", 0))
    with pytest.raises(ValueError, match="overlap"):
        list(sliding_windows("abc", 3, -1))
    with pytest.raises(ValueError, match="overlap"):
        list(sliding_windows("abc", 3, 3))


def test_span_reconstruction_with_unicode_and_crlf() -> None:
    """Every produced span is valid and the windows cover the whole text."""
    text = "primera línea\r\nsegunda 😀 línea\r\n"
    windows = list(sliding_windows(text, 12, 2))
    assert windows[0][0] == 0
    assert windows[-1][1] == len(text)
    assert all(
        current[0] <= previous[1]
        for previous, current in zip(windows, windows[1:])
    )
    assert all(text[start:end] for start, end in windows)
    assert all(end - start <= 12 for start, end in windows)
    assert text[windows[0][0]:windows[0][1]].startswith("primera")


def test_normalize_unicode_applies_nfkc() -> None:
    """Compatibility characters are normalised without changing case."""
    assert normalize_unicode("ﬁle") == "file"
    assert normalize_unicode("ＡＢＣ") == "ABC"
    assert normalize_unicode("Qwen3ForCausalLM") == "Qwen3ForCausalLM"
    assert normalize_unicode("e\u0301") == "é"
