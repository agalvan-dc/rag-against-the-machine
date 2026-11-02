"""Tests for the Markdown documentation chunker."""

from __future__ import annotations

import pytest

from src.chunking.base import MAX_CHUNK_SIZE, Chunk
from src.chunking.markdown_chunker import MarkdownChunker

FILE = "data/raw/vllm-0.10.1/docs/sample.md"


def _assert_valid(
    source: str,
    chunks: list[Chunk],
    max_size: int = MAX_CHUNK_SIZE,
) -> None:
    """Check the mandatory span and size invariants."""
    for chunk in chunks:
        assert 0 <= chunk.first < chunk.last <= len(source)
        assert chunk.last - chunk.first <= max_size
        assert chunk.text == source[chunk.first:chunk.last]
        assert chunk.text.strip()
        assert chunk.lang == "markdown"


def test_heading_inside_fenced_code_is_not_detected() -> None:
    """A ``#`` inside a fence does not become a breadcrumb."""
    source = (
        "# Title\n\nIntro.\n\n"
        "```python\n# not a heading\nprint(1)\n```\n\n"
        "## Section\n\nText.\n"
    )

    chunks = MarkdownChunker().chunk(source, file_path=FILE)
    breadcrumbs = {chunk.breadcrumb for chunk in chunks}

    assert breadcrumbs == {"Title", "Title > Section"}
    assert all(
        "not a heading" not in (chunk.breadcrumb or "")
        for chunk in chunks
    )


def test_nested_headings_build_a_breadcrumb_path() -> None:
    """The breadcrumb follows the active heading stack."""
    source = (
        "# A\n\ntext a\n\n"
        "## B\n\ntext b\n\n"
        "### C\n\ntext c\n\n"
        "## D\n\ntext d\n"
    )

    chunks = MarkdownChunker().chunk(source, file_path=FILE)
    breadcrumbs = [chunk.breadcrumb for chunk in chunks]

    assert breadcrumbs == ["A", "A > B", "A > B > C", "A > D"]


def test_front_matter_is_not_parsed_as_headings() -> None:
    """YAML front matter may contain ``#`` without creating sections."""
    source = (
        "---\n"
        "title: Sample\n"
        "# not a heading\n"
        "---\n\n"
        "# Real\n\nText\n"
    )

    chunks = MarkdownChunker().chunk(source, file_path=FILE)

    assert chunks[0].breadcrumb is None
    assert chunks[0].text.startswith("---")
    assert chunks[1].breadcrumb == "Real"


def test_trailing_hashes_are_removed_from_headings() -> None:
    """ATX closing hashes do not pollute the breadcrumb."""
    source = "## Section ##\n\nText\n"

    chunk = MarkdownChunker().chunk(source, file_path=FILE)[0]

    assert chunk.breadcrumb == "Section"


def test_small_sections_are_kept_together() -> None:
    """A small section becomes exactly one chunk."""
    source = "# One\n\ntext\n\n## Two\n\nmore\n"

    chunks = MarkdownChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 2
    assert chunks[0].text == "# One\n\ntext\n\n"
    assert chunks[1].text == "## Two\n\nmore\n"
    _assert_valid(source, chunks)


def test_oversized_section_falls_back_to_blocks() -> None:
    """A large section is split into bounded blocks."""
    source = "# Big\n\n" + "\n\n".join(
        f"Paragraph {index} " + "x" * 120
        for index in range(40)
    )

    chunks = MarkdownChunker(max_chunk_size=300).chunk(
        source,
        file_path=FILE,
    )

    assert len(chunks) > 1
    assert chunks[0].text.startswith("# Big")
    assert all(chunk.length <= 300 for chunk in chunks)
    assert all(chunk.breadcrumb == "Big" for chunk in chunks)
    assert chunks[-1].last == len(source)
    covered = sum(chunk.length for chunk in chunks)
    assert covered / len(source) >= 0.9
    _assert_valid(source, chunks, 300)


def test_breadcrumb_enriches_search_text_only() -> None:
    """Body chunks keep their span while search text gets the breadcrumb."""
    source = "# Big\n\n" + "\n\n".join(
        f"Paragraph {index} " + "x" * 120
        for index in range(20)
    )

    chunks = MarkdownChunker(max_chunk_size=300).chunk(
        source,
        file_path=FILE,
    )
    body_only = next(
        chunk for chunk in chunks if "# Big" not in chunk.text
    )

    assert "# Big" not in body_only.text
    assert "Big" in body_only.search_text
    assert body_only.text == source[body_only.first:body_only.last]


def test_document_without_headings_is_one_section() -> None:
    """Plain Markdown is chunked without a breadcrumb."""
    source = "Just a paragraph.\n\nAnother paragraph.\n"

    chunks = MarkdownChunker().chunk(source, file_path=FILE)

    assert len(chunks) == 1
    assert chunks[0].breadcrumb is None
    _assert_valid(source, chunks)


def test_empty_and_whitespace_text_returns_nothing() -> None:
    """There is nothing to chunk in an empty file."""
    chunker = MarkdownChunker()

    assert chunker.chunk("", file_path=FILE) == []
    assert chunker.chunk("  \n\n", file_path=FILE) == []


def test_invalid_max_chunk_size_is_rejected() -> None:
    """The configured limit must stay inside the subject bounds."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        MarkdownChunker(max_chunk_size=0)
    with pytest.raises(ValueError, match="max_chunk_size"):
        MarkdownChunker(max_chunk_size=MAX_CHUNK_SIZE + 1)
