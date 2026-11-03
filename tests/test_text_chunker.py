"""Tests for the generic text and configuration chunker."""

from __future__ import annotations

import pytest

from src.chunking.base import MAX_CHUNK_SIZE, Chunk
from src.chunking.text_chunker import TextChunker

FILE = "data/raw/vllm-0.10.1/requirements/test.txt"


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
        assert chunk.lang == "text"
        identifiers.add(chunk.chunk_id)
    assert len(identifiers) == len(chunks)


def test_small_file_becomes_one_chunk() -> None:
    """A file that fits is returned verbatim."""
    source = "torch==2.4.0\nnumpy>=1.26\n"

    chunks = TextChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text == source
    assert chunks[0].first == 0
    assert chunks[0].last == len(source)
    _assert_valid(source, chunks)


def test_large_text_uses_line_windows_with_overlap() -> None:
    """Large files are split into overlapping line windows."""
    source = "\n".join(
        f"line {index} " + "x" * 50
        for index in range(120)
    )

    chunks = TextChunker(max_chunk_size=300).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    assert chunks[0].first == 0
    assert chunks[-1].last == len(source)
    assert all(chunk.length <= 300 for chunk in chunks)
    assert any(
        current.first < previous.last
        for previous, current in zip(chunks, chunks[1:])
    )
    _assert_valid(source, chunks, 300)


def test_paragraphs_are_packed_without_splitting_them() -> None:
    """Whole paragraphs are preferred over arbitrary line windows."""
    paragraphs = [
        f"Paragraph {index} " + "x" * 80
        for index in range(8)
    ]
    source = "\n\n".join(paragraphs) + "\n"

    chunks = TextChunker(max_chunk_size=250).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    for paragraph in paragraphs:
        matches = [chunk for chunk in chunks if paragraph in chunk.text]
        assert len(matches) == 1
    emitted = "".join(chunk.text for chunk in chunks)
    assert "".join(emitted.split()) == "".join(source.split())
    _assert_valid(source, chunks, 250)


def test_single_oversized_paragraph_falls_back_to_windows() -> None:
    """A paragraph with no blank lines still respects the size limit."""
    source = "x" * 1000

    chunks = TextChunker(max_chunk_size=200).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    assert all(chunk.length <= 200 for chunk in chunks)
    assert chunks[-1].last == len(source)
    _assert_valid(source, chunks, 200)


def test_paragraph_packing_preserves_crlf_boundaries() -> None:
    """CRLF files keep exact offsets while being split at blank lines."""
    source = "first paragraph\r\nsecond line\r\n\r\nthird paragraph\r\n"

    chunks = TextChunker(max_chunk_size=40).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) == 2
    assert chunks[0].text == "first paragraph\r\nsecond line\r\n"
    assert chunks[1].text == "third paragraph\r\n"
    _assert_valid(source, chunks, 40)


def test_minified_json_falls_back_to_character_windows() -> None:
    """A single very long line is split by characters."""
    source = '{"key": "' + "a" * 1000 + '"}\n'

    chunks = TextChunker(max_chunk_size=200).chunk(
        source,
        file_path="data/raw/vllm-0.10.1/data.json",
    )

    assert len(chunks) > 1
    assert chunks[0].first == 0
    assert chunks[-1].last == len(source)
    assert all(chunk.length <= 200 for chunk in chunks)
    _assert_valid(source, chunks, 200)


def test_unicode_and_crlf_spans_are_exact() -> None:
    """Accents and Windows newlines do not shift the offsets."""
    source = "primera línea\r\nsegunda 😀 línea\r\n"

    chunks = TextChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].text == source
    _assert_valid(source, chunks)


def test_empty_and_whitespace_text_returns_nothing() -> None:
    """There is nothing to chunk in an empty file."""
    chunker = TextChunker()

    assert chunker.chunk("", file_path=FILE) == []
    assert chunker.chunk("  \n\n\t", file_path=FILE) == []


def test_invalid_max_chunk_size_is_rejected() -> None:
    """The configured limit must stay inside the subject bounds."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        TextChunker(max_chunk_size=0)
    with pytest.raises(ValueError, match="max_chunk_size"):
        TextChunker(max_chunk_size=MAX_CHUNK_SIZE + 1)
