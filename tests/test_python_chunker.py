"""Tests for the AST-based Python chunker."""

from __future__ import annotations

import pytest

from src.chunking.base import MAX_CHUNK_SIZE, Chunk
from src.chunking.python_chunker import PythonChunker

FILE = "data/raw/vllm-0.10.1/tests/sample.py"


def _assert_valid(
    source: str,
    chunks: list[Chunk],
    max_size: int = MAX_CHUNK_SIZE,
) -> None:
    """Check the mandatory span and size invariants."""
    identifiers = set()
    for chunk in chunks:
        assert 0 <= chunk.first < chunk.last <= len(source)
        assert chunk.last - chunk.first <= max_size
        assert chunk.text == source[chunk.first:chunk.last]
        assert chunk.text.strip()
        assert chunk.lang == "python"
        identifiers.add(chunk.chunk_id)
    assert len(identifiers) == len(chunks)


def test_small_module_is_packed_into_one_chunk() -> None:
    """Small imports, constants and definitions share a chunk."""
    source = (
        '"""Module docstring."""\n'
        "\n"
        "import os\n"
        "\n"
        "CONSTANT = 1\n"
        "\n"
        "def alpha():\n"
        "    return 1\n"
    )

    chunks = PythonChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text == source
    assert chunks[0].first == 0
    assert chunks[0].last == len(source)
    assert chunks[0].symbol is None


def test_function_chunk_starts_at_def_not_at_a_comment() -> None:
    """Leading comments are not part of an AST node span."""
    source = "# leading comment\ndef target():\n    return 1\n"

    chunks = PythonChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("def target")
    assert chunks[0].symbol == "target"
    assert chunks[0].first == source.index("def target")


def test_decorator_is_included_in_the_span() -> None:
    """Decorators stay inside the function chunk."""
    source = "@decorator\ndef target():\n    return 1\n"

    chunks = PythonChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("@decorator")
    assert chunks[0].symbol == "target"


def test_oversized_class_splits_into_members() -> None:
    """A large class is split into a header and its members."""
    source = 'class Big:\n    """Big class."""\n\n'
    source += "".join(
        f"    def method_{index}(self):\n"
        f"        return {index}\n\n"
        for index in range(20)
    )

    chunks = PythonChunker(max_chunk_size=120).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    assert chunks[0].text.startswith("class Big")
    assert any("def method_0" in chunk.text for chunk in chunks)
    assert all(chunk.length <= 120 for chunk in chunks)
    _assert_valid(source, chunks, 120)


def test_oversized_function_splits_into_statements() -> None:
    """A large function is split into a header and grouped statements."""
    source = "def big():\n" + "".join(
        f"    value_{index} = {index}\n"
        for index in range(100)
    )

    chunks = PythonChunker(max_chunk_size=300).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    assert chunks[0].text.startswith("def big")
    assert any("value_0 = 0" in chunk.text for chunk in chunks)
    assert all(chunk.length <= 300 for chunk in chunks)
    _assert_valid(source, chunks, 300)


def test_long_single_line_falls_back_to_character_windows() -> None:
    """A minified or generated line is split by characters."""
    source = 'X = "' + "a" * 1000 + '"\n'

    chunks = PythonChunker(max_chunk_size=200).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    assert chunks[0].first == 0
    assert chunks[-1].last == len(source)
    assert all(chunk.length <= 200 for chunk in chunks)
    _assert_valid(source, chunks, 200)


def test_syntax_error_falls_back_to_line_windows() -> None:
    """Invalid Python still produces bounded chunks."""
    source = "def broken(:\n" + "".join(
        f"line {index} " + "x" * 60 + "\n"
        for index in range(30)
    )

    chunks = PythonChunker(max_chunk_size=300).chunk(
        source,
        file_path=FILE,
    )

    assert chunks
    assert chunks[0].first == 0
    assert chunks[-1].last == len(source)
    assert all(chunk.length <= 300 for chunk in chunks)
    _assert_valid(source, chunks, 300)


def test_unicode_offsets_are_exact() -> None:
    """Accented characters before a definition do not shift the span."""
    source = '# café\n\ndef target():\n    return "é"\n'

    chunks = PythonChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("def target")
    assert chunks[0].text == source[chunks[0].first:chunks[0].last]


def test_comment_only_file_still_produces_a_chunk() -> None:
    """Files without AST nodes fall back to the whole text."""
    source = "# only comments\n# more comments\n"

    chunks = PythonChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text == source
    _assert_valid(source, chunks)


def test_empty_and_whitespace_text_returns_nothing() -> None:
    """There is nothing to chunk in an empty file."""
    chunker = PythonChunker()

    assert chunker.chunk("", file_path=FILE) == []
    assert chunker.chunk("   \n\n", file_path=FILE) == []


def test_invalid_max_chunk_size_is_rejected() -> None:
    """The configured limit must stay inside the subject bounds."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        PythonChunker(max_chunk_size=0)
    with pytest.raises(ValueError, match="max_chunk_size"):
        PythonChunker(max_chunk_size=MAX_CHUNK_SIZE + 1)
