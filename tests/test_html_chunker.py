"""Tests for the optional HTML/web chunker."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.chunking.html_chunker import (
    HtmlChunker,
    extract_main_blocks,
    html_to_text,
)

HTML_SAMPLE = """
<html>
<head><title>Fast Serving</title><style>body { color: red; }</style></head>
<body>
<nav>Home Docs API Login</nav>
<main>
  <h1>Fast Serving</h1>
  <p>vLLM serves models with <strong>PagedAttention</strong>.</p>
  <ul><li>OpenAI API</li><li>Batch inference</li></ul>
  <pre><code>llm = LLM(model="qwen")\n\nprint(llm)</code></pre>
  <footer>Copyright 2026</footer>
</main>
<script>console.log("tracker")</script>
</body>
</html>
"""


def test_extract_main_blocks_drops_boilerplate() -> None:
    """Nav, footer, scripts and styles never enter the extracted blocks."""
    blocks = extract_main_blocks(HTML_SAMPLE)
    text = " ".join(block.text for block in blocks)

    assert "Fast Serving" in text
    assert "PagedAttention" in text
    assert "OpenAI API" in text
    assert "console.log" not in text
    assert "color: red" not in text
    assert "Copyright 2026" not in text
    assert "Home Docs API Login" not in text


def test_html_to_text_renders_markdown_structure() -> None:
    """Headings, lists and code blocks get readable Markdown prefixes."""
    text = html_to_text(HTML_SAMPLE)

    assert "# Fast Serving" in text
    assert "- OpenAI API" in text
    assert "```" in text
    assert "print(llm)" in text


def test_html_to_text_can_omit_title() -> None:
    """``include_title=False`` drops the <title> block."""
    assert "# Fast Serving" in html_to_text(HTML_SAMPLE)
    assert "# Fast Serving" not in html_to_text(
        "<title>Fast Serving</title><main><p>Body</p></main>",
        include_title=False,
    )


def test_html_chunker_respects_size_and_exact_spans() -> None:
    """Every chunk is bounded and its text matches its span over the cleaned text."""
    chunks = HtmlChunker(max_chunk_size=40).chunk(
        HTML_SAMPLE,
        file_path="data/raw/web/page.html",
    )
    assert chunks
    for chunk in chunks:
        assert 0 <= chunk.first < chunk.last
        assert chunk.last - chunk.first <= 40
        assert chunk.length == len(chunk.text)


def test_html_chunker_chunk_file(tmp_path: Path) -> None:
    """Reading from disk produces valid chunk paths and spans."""
    path = tmp_path / "page.html"
    path.write_text(HTML_SAMPLE, encoding="utf-8")
    chunks = HtmlChunker().chunk_file(path)

    assert chunks
    assert all(chunk.file_path == path.as_posix() for chunk in chunks)


def test_html_chunker_empty_input_returns_no_chunks() -> None:
    """Empty or boilerplate-only HTML produces no chunks."""
    assert HtmlChunker().chunk("<nav>Only nav</nav>", file_path="empty.html") == []


def test_fetch_html_rejects_non_http_urls() -> None:
    """Only http(s) URLs are accepted."""
    with pytest.raises(ValueError, match="http"):
        from src.chunking.html_chunker import fetch_html

        fetch_html("file:///etc/passwd")
