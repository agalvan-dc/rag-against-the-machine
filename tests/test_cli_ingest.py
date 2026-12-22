"""Tests for optional PDF/HTML ingestion CLI helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cli import RagCLI
from src.chunking.html_chunker import extract_main_blocks


HTML_PAGE = """<html>
<head><title>Docs</title><style>.nav { color: red }</style></head>
<body>
  <nav>Home API</nav>
  <main>
    <h1>Engine</h1>
    <p>PagedAttention manages the KV cache.</p>
    <pre><code>llm = LLM(model="qwen")</code></pre>
  </main>
  <footer>Copyright</footer>
</body>
</html>
"""


def test_ingest_html_directory_preserves_relative_paths_and_main_content(
    tmp_path: Path,
) -> None:
    """HTML files are cleaned into derived Markdown under matching paths."""
    source = tmp_path / "raw"
    nested = source / "docs"
    nested.mkdir(parents=True)
    (nested / "engine.html").write_text(HTML_PAGE, encoding="utf-8")
    derived = tmp_path / "derived"

    message = RagCLI().ingest_html(
        str(source),
        str(derived),
        corpus_root=str(source),
        chunks=True,
    )

    assert "Converted 1 HTML file(s)" in message
    assert "chunks:" in message
    target = derived / "docs" / "engine.md"
    assert target.exists()
    text = target.read_text(encoding="utf-8")
    assert "# Engine" in text
    assert "PagedAttention" in text
    assert "llm = LLM" in text
    assert "Copyright" not in text
    assert "Home API" not in text
    assert extract_main_blocks(HTML_PAGE)


def test_ingest_html_rejects_missing_source_and_empty_directory(
    tmp_path: Path,
) -> None:
    """Expected errors are actionable and never tracebacks from the CLI."""
    with pytest.raises(FileNotFoundError, match="HTML source"):
        RagCLI().ingest_html(str(tmp_path / "missing"), str(tmp_path / "out"))
    with pytest.raises(ValueError, match="No .html"):
        RagCLI().ingest_html(str(tmp_path), str(tmp_path / "out"))


def test_ingest_pdf_validates_table_mode_and_source(tmp_path: Path) -> None:
    """PDF ingestion validates its flags before importing optional packages."""
    with pytest.raises(ValueError, match="table_mode"):
        RagCLI().ingest_pdf(str(tmp_path), str(tmp_path / "out"), table_mode="csv")
    with pytest.raises(FileNotFoundError, match="PDF source"):
        RagCLI().ingest_pdf(str(tmp_path / "missing.pdf"), str(tmp_path / "out"))
    with pytest.raises(ValueError, match="No .pdf"):
        RagCLI().ingest_pdf(str(tmp_path), str(tmp_path / "out"))


def test_ingest_pdf_converts_directory_to_derived_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PDF tree becomes derived Markdown with relative paths preserved."""
    from src.cli import RagCLI as CLI
    from src.chunking import pdf_chunker

    source = tmp_path / "raw"
    (source / "guides").mkdir(parents=True)
    pdf_file = source / "guides" / "manual.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")
    derived = tmp_path / "derived"

    def fake_convert(
        pdf_path: str | Path,
        *,
        derived_root: str | Path,
        corpus_root: str | Path | None = None,
        table_mode: str = "markdown",
    ) -> Path:
        assert Path(pdf_path) == pdf_file
        assert table_mode == "tsv"
        assert corpus_root is not None and Path(corpus_root) == source
        target = (Path(derived_root) / "guides" / "manual.md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Manual\n\n| a | b |\n", encoding="utf-8")
        return target

    monkeypatch.setattr(pdf_chunker, "pdf_file_to_markdown_path", fake_convert)
    message = CLI().ingest_pdf(
        str(source),
        str(derived),
        corpus_root=str(source),
        table_mode="tsv",
    )

    assert "Converted 1 PDF file(s)" in message
    assert (derived / "guides" / "manual.md").read_text(
        encoding="utf-8"
    ) == "# Manual\n\n| a | b |\n"
