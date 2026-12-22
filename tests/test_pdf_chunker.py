"""Tests for PDF extraction helpers and table rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.chunking.pdf_chunker import (
    PdfChunker,
    PdfDocument,
    PdfPage,
    PdfTable,
    extract_pdf_document,
    normalize_cell,
    pdf_to_markdown,
    pdf_to_plain_text,
    render_table,
    table_to_json_block,
    table_to_markdown,
    table_to_tsv,
)


def _table() -> PdfTable:
    return PdfTable(
        page_number=2,
        rows=[
            ["Name", "Value"],
            ["batch_size", "8"],
            ["max_model_len", None],
        ],
        caption="Runtime defaults",
    )


def test_normalize_cell_handles_none_and_newlines() -> None:
    """Missing values become empty strings and newlines collapse safely."""
    assert normalize_cell(None) == ""
    assert normalize_cell("  a\n  b \r\n c ") == "a b c"


def test_table_to_markdown_escapes_pipes() -> None:
    """Pipes inside cells are escaped so Markdown tables stay valid."""
    table = PdfTable(page_number=1, rows=[["a|b", "x"], ["c", "y"]])
    rendered = table_to_markdown(table)

    assert "a\\|b" in rendered
    assert "| --- | --- |" in rendered
    assert "page 1" in rendered


def test_table_to_markdown_uses_caption() -> None:
    """Rendered tables keep page and caption for traceability."""
    rendered = table_to_markdown(_table())

    assert "page 2" in rendered
    assert "Runtime defaults" in rendered
    assert "batch_size" in rendered
    assert "| col1 | col2 |" not in rendered


def test_table_to_tsv_and_json() -> None:
    """TSV and JSON modes preserve rows without Markdown formatting issues."""
    table = _table()
    tsv = table_to_tsv(table)
    js = table_to_json_block(table)

    assert "```tsv" in tsv
    assert "batch_size\t8" in tsv
    assert '"page": 2' in js
    assert '"rows"' in js


def test_render_table_modes() -> None:
    """Unsupported modes and 'skip' behave predictably."""
    assert render_table(_table(), mode="skip") == ""
    assert "```" in render_table(_table(), mode="tsv")
    with pytest.raises(ValueError, match="Unsupported table mode"):
        render_table(_table(), mode="csv")


def test_pdf_to_markdown_and_plain_text() -> None:
    """Pages, markers and tables appear in document order."""
    doc = PdfDocument(
        path="docs/guide.pdf",
        pages=[
            PdfPage(page_number=1, text="Intro paragraph", tables=[]),
            PdfPage(page_number=2, text="Details", tables=[_table()]),
        ],
        metadata={"Title": "Guide"},
    )
    md = pdf_to_markdown(doc)
    plain = pdf_to_plain_text(doc)

    assert md.startswith("# Guide")
    assert "## Page 1" in md
    assert "## Page 2" in md
    assert "batch_size" in md
    assert "Page 2" in plain
    assert "batch_size" in plain


def test_pdf_chunker_delegates_to_markdown_and_caps_size() -> None:
    """Rendered PDF text is chunked with the standard bounded contract."""
    doc = PdfDocument(
        path="docs/guide.pdf",
        pages=[PdfPage(page_number=1, text="word " * 500, tables=[])],
        metadata={},
    )
    rendered = pdf_to_markdown(doc)
    chunks = PdfChunker(max_chunk_size=200).chunk(
        rendered, file_path="docs/guide.md"
    )

    assert chunks
    assert all(chunk.last - chunk.first <= 200 for chunk in chunks)
    assert all(chunk.text == rendered[chunk.first : chunk.last] for chunk in chunks)


def test_write_derived_markdown(tmp_path: Path) -> None:
    """Derived Markdown is written to disk for normal indexing."""
    from src.chunking.pdf_chunker import write_derived_markdown

    doc = PdfDocument(
        path="docs/guide.pdf",
        pages=[PdfPage(page_number=1, text="Hello PDF", tables=[])],
        metadata={},
    )
    target = tmp_path / "derived" / "guide.md"
    written = write_derived_markdown(doc, output_path=target)

    assert written == target
    assert "Hello PDF" in target.read_text(encoding="utf-8")


def test_extract_pdf_document_requires_file_and_extension(tmp_path: Path) -> None:
    """Missing files and non-PDF extensions fail with actionable errors."""
    with pytest.raises(FileNotFoundError):
        extract_pdf_document(tmp_path / "missing.pdf")
    bad = tmp_path / "notes.txt"
    bad.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="\\.pdf"):
        extract_pdf_document(bad)
