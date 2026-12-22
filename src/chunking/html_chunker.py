"""HTML chunker for web pages and scraped documentation.

Goal: keep the "juicy" content (title, headings, paragraphs, lists, code,
tables) and discard boilerplate (nav, footer, scripts, ads, forms).

This module is intentionally stdlib-only so it can run in the same environment
as the mandatory pipeline. The output reuses the same :class:`Chunk` contract
as the other chunkers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

from src.chunking.base import BaseChunker, Chunk, line_windows
from src.utils.io import atomic_write_text

# Tags whose text content is usually boilerplate/noise for RAG.
SKIP_TAGS: frozenset[str] = frozenset({
    "script", "style", "noscript", "svg", "canvas", "iframe",
    "nav", "footer", "aside", "form", "button", "header",
})

# Tags that should start/end a logical text block.
BLOCK_TAGS: frozenset[str] = frozenset({
    "h1", "h2", "h3", "h4", "h5", "h6",
    "p", "li", "pre", "code", "blockquote",
    "td", "th", "tr", "article", "section", "main", "div",
})

_MAIN_TAGS: frozenset[str] = frozenset({"main", "article"})
_PRESERVE_TAGS: frozenset[str] = frozenset({"pre", "code"})
_CHARSET_RE = re.compile(
    r"charset\s*=\s*[\"']?\s*([a-zA-Z0-9_\-]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class HtmlBlock:
    """A cleaned text block extracted from HTML.

    Attributes:
        text: Visible text content.
        tag: Source tag name (e.g. "h1", "p", "pre").
        heading_level: 1-6 for heading tags, else 0.
        in_main: Whether the block was inside ``<main>`` or ``<article>``.
    """

    text: str
    tag: str
    heading_level: int = 0
    in_main: bool = False


class _JuicyHTMLExtractor(HTMLParser):
    """Extract visible content blocks while skipping boilerplate tags.

    Tracks a skip-depth counter for ``SKIP_TAGS`` and a main-depth counter for
    ``<main>``/``<article>``. Block tags flush buffered text into an
    :class:`HtmlBlock`, preserving newlines inside ``<pre>``/``<code>`` and
    collapsing whitespace elsewhere.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[HtmlBlock] = []
        self._skip_depth: int = 0
        self._main_depth: int = 0
        self._buffer: list[str] = []
        self._current_block_tag: str = "p"
        self._preserve: bool = False

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        """Enter a tag; update skip state and block boundaries."""
        if tag in SKIP_TAGS:
            self.flush()
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "br":
            self._buffer.append("\n")
            return
        if tag in BLOCK_TAGS or tag == "title":
            self.flush()
            self._current_block_tag = tag
            self._preserve = tag in _PRESERVE_TAGS
        if tag in _MAIN_TAGS:
            self._main_depth += 1

    def handle_endtag(self, tag: str) -> None:
        """Leave a tag; flush block when a block tag closes."""
        if tag in SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _MAIN_TAGS:
            self._main_depth = max(0, self._main_depth - 1)
        if tag in BLOCK_TAGS or tag == "title":
            self.flush()

    def handle_data(self, data: str) -> None:
        """Accumulate visible text unless inside a skipped subtree."""
        if self._skip_depth:
            return
        self._buffer.append(data)

    def flush(self) -> None:
        """Flush the current buffer into a block if it has content."""
        if not self._buffer:
            return
        raw = "".join(self._buffer)
        self._buffer.clear()
        if self._preserve:
            text = raw.strip("\n")
        else:
            text = " ".join(raw.split())
        tag = self._current_block_tag
        heading_level = (
            int(tag[1])
            if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit()
            else 0
        )
        if text.strip():
            self.blocks.append(
                HtmlBlock(
                    text=text,
                    tag=tag,
                    heading_level=heading_level,
                    in_main=self._main_depth > 0,
                )
            )
        self._preserve = False

    def get_blocks(self) -> list[HtmlBlock]:
        """Return cleaned, non-empty blocks in document order."""
        self.flush()
        return self.blocks


def extract_main_blocks(html: str) -> list[HtmlBlock]:
    """Parse HTML and return cleaned content blocks.

    Prefers blocks inside ``<main>``/``<article>`` when those regions contain
    enough text, and drops duplicate or low-content boilerplate blocks.
    """
    extractor = _JuicyHTMLExtractor()
    extractor.feed(html)
    extractor.close()
    blocks = extractor.get_blocks()

    main_text = sum(len(block.text) for block in blocks if block.in_main)
    if main_text >= 120:
        blocks = [block for block in blocks if block.in_main]

    cleaned: list[HtmlBlock] = []
    seen: set[str] = set()
    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        letters = sum(1 for char in text if char.isalpha())
        if len(text) < 3 and not block.heading_level:
            continue
        if letters == 0 and block.tag not in {"pre", "code"}:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            HtmlBlock(
                text=text,
                tag=block.tag,
                heading_level=block.heading_level,
                in_main=block.in_main,
            )
        )
    return cleaned


def _render_block(block: HtmlBlock) -> str:
    """Render one cleaned block into Markdown-ish plain text."""
    if block.tag == "title":
        return f"# {block.text}"
    if block.heading_level:
        return "#" * block.heading_level + f" {block.text}"
    if block.tag == "li":
        return f"- {block.text}"
    if block.tag in _PRESERVE_TAGS:
        return f"```\n{block.text}\n```"
    if block.tag in {"td", "th"}:
        return f"| {block.text} |"
    return block.text


def html_to_text(html: str, *, include_title: bool = True) -> str:
    """Convert HTML into plain text/Markdown-ish text for chunking."""
    blocks = extract_main_blocks(html)
    if not include_title:
        blocks = [block for block in blocks if block.tag != "title"]
    rendered = [_render_block(block) for block in blocks]
    return "\n\n".join(rendered).strip() + ("\n" if rendered else "")


class HtmlChunker(BaseChunker):
    """Chunk HTML pages by extracted semantic blocks.

    Strategy:
    1. Extract main blocks (remove boilerplate).
    2. Render blocks to clean text.
    3. Pack consecutive blocks until ``max_chunk_size``.
    4. Never emit chunks over ``max_chunk_size``; hard-split oversized blocks.
    5. Return ``Chunk`` objects with offsets over the *rendered cleaned text*.
    """

    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Split cleaned HTML content into Chunk objects."""
        blocks = extract_main_blocks(text)
        if not blocks:
            return []
        return self._chunk_rendered(blocks, file_path=file_path)

    def _chunk_rendered(
        self,
        blocks: list[HtmlBlock],
        *,
        file_path: str,
    ) -> list[Chunk]:
        """Pack rendered blocks into bounded chunks with exact offsets."""
        rendered_parts: list[str] = []
        spans: list[tuple[int, int]] = []
        position = 0
        for block in blocks:
            piece = _render_block(block)
            first = position
            last = first + len(piece)
            rendered_parts.append(piece)
            spans.append((first, last))
            position = last + 2  # Blank-line separator between rendered blocks.
        rendered = "\n\n".join(rendered_parts)

        def make_chunk(first: int, last: int) -> Chunk:
            return Chunk.from_span(
                rendered,
                file_path=file_path,
                first=first,
                last=last,
                lang="text",
                max_chunk_size=self.max_chunk_size,
            )

        def split_oversized(first: int, last: int) -> list[Chunk]:
            result: list[Chunk] = []
            for win_first, win_last in line_windows(
                rendered,
                self.max_chunk_size,
                first=first,
                last=last,
            ):
                cursor = win_first
                while cursor < win_last:
                    end = min(cursor + self.max_chunk_size, win_last)
                    result.append(make_chunk(cursor, end))
                    cursor = end
            return result

        chunks: list[Chunk] = []
        start = spans[0][0]
        for index, (block_first, block_last) in enumerate(spans):
            flush_end = block_first
            if index > 0:
                # Exclude the blank-line separator between rendered blocks.
                flush_end = max(start, block_first - 2)
            if block_last - block_first > self.max_chunk_size:
                if flush_end > start:
                    chunks.append(make_chunk(start, flush_end))
                chunks.extend(split_oversized(block_first, block_last))
                start = block_last
                continue
            if block_last - start > self.max_chunk_size:
                if flush_end > start:
                    chunks.append(make_chunk(start, flush_end))
                start = block_first
        if start < len(rendered):
            chunks.append(make_chunk(start, len(rendered)))
        return chunks

    def chunk_file(self, path: str | Path) -> list[Chunk]:
        """Read an HTML file and chunk it."""
        file_path = Path(path).expanduser()
        html = file_path.read_text(encoding="utf-8", errors="replace")
        return self.chunk(html, file_path=file_path.as_posix())

    def write_clean_markdown(self, path: str | Path, output_path: str | Path) -> Path:
        """Convert an HTML file to a derived Markdown file for normal indexing."""
        source = Path(path).expanduser()
        html = source.read_text(encoding="utf-8", errors="replace")
        target = Path(output_path).expanduser()
        atomic_write_text(target, html_to_text(html))
        return target


def fetch_html(url: str, *, timeout: float = 10.0) -> str:
    """Fetch a web page as decoded text using the standard library."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("Only http:// and https:// URLs are supported.")
    request = Request(url, headers={"User-Agent": "rag-against-the-machine/1.0"})
    with urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get("Content-Type", "")
        if content_type and not any(
            kind in content_type.lower()
            for kind in ("html", "text/plain", "xhtml")
        ):
            raise ValueError(
                f"Unsupported content type for '{url}': {content_type}"
            )
        raw = response.read()
        charset = str(response.headers.get_content_charset() or "")
        head = raw[:2048].decode("ascii", errors="ignore")
        if not charset:
            match = _CHARSET_RE.search(head)
            charset = match.group(1) if match else "utf-8"
    return str(raw.decode(charset, errors="replace"))


def chunk_url(url: str, *, max_chunk_size: int = 2000) -> list[Chunk]:
    """Fetch a URL and return chunks of its main content."""
    html = fetch_html(url)
    return HtmlChunker(max_chunk_size).chunk(html, file_path=url)
