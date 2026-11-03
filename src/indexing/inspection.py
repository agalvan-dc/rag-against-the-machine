"""Read-only indexing inspection helpers.

Builds chunks and an in-memory :class:`~src.indexing.lexical.BM25Index` from a
file or directory and formats a human-readable report. The report shows the
chunk boundaries, sizes, symbols or breadcrumbs, a text preview, corpus
statistics and, optionally, the BM25 ranking for a query. This makes the
indexing stage observable before persistence and retrieval exist.

The helpers never write to ``data/processed`` and never read the ground-truth
datasets. They are used by the ``inspect_chunks`` CLI command and by tests.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from src.chunking import (
    MAX_CHUNK_SIZE,
    BaseChunker,
    Chunk,
    MarkdownChunker,
    PythonChunker,
    TextChunker,
)
from src.indexing.lexical import BM25Index
from src.indexing.tokenizer import Tokenizer
from src.indexing.walker import CorpusWalker
from src.utils.io import read_text

_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
"""Extensions handled by the Markdown chunker instead of the text fallback."""


def chunker_for_path(
    path: str | Path,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> BaseChunker:
    """Return the chunker that the indexer would use for ``path``.

    Args:
        path: Corpus file name or logical path.
        max_chunk_size: Maximum characters per emitted chunk.

    Returns:
        :class:`PythonChunker` for ``.py``, :class:`MarkdownChunker` for
        Markdown and :class:`TextChunker` for everything else.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return PythonChunker(max_chunk_size=max_chunk_size)
    if suffix in _MARKDOWN_SUFFIXES:
        return MarkdownChunker(max_chunk_size=max_chunk_size)
    return TextChunker(max_chunk_size=max_chunk_size)


def collect_chunks(
    path: str | Path,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    max_files: int | None = None,
) -> list[Chunk]:
    """Chunk one file or every indexable file under a directory.

    Args:
        path: File or corpus directory to inspect.
        max_chunk_size: Maximum characters per emitted chunk.
        max_files: Optional limit on the number of directory files read. It is
            ignored for a single file.

    Returns:
        Chunks in deterministic file and source order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        NotADirectoryError: If a directory was expected but not found.
        ValueError: If a directory contains no indexable files.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: '{target}'.")

    if target.is_file():
        text = read_text(target)
        chunker = chunker_for_path(target, max_chunk_size=max_chunk_size)
        return chunker.chunk(text, file_path=target.as_posix())

    walker = CorpusWalker(target)
    chunks: list[Chunk] = []
    for index, corpus_file in enumerate(walker.walk()):
        if max_files is not None and index >= max_files:
            break
        text = read_text(corpus_file.absolute_path)
        chunker = chunker_for_path(
            corpus_file.logical_path,
            max_chunk_size=max_chunk_size,
        )
        chunks.extend(
            chunker.chunk(text, file_path=corpus_file.logical_path)
        )
    return chunks


def preview_text(text: str, *, width: int = 72) -> str:
    """Collapse whitespace and shorten text for one report line."""
    collapsed = " ".join(text.split())
    if width <= 3:
        return collapsed[:width]
    if len(collapsed) <= width:
        return collapsed
    return f"{collapsed[: width - 3]}..."


def format_index_summary(
    chunks: Sequence[Chunk],
    index: BM25Index,
) -> str:
    """Format corpus and BM25 statistics for the preview report."""
    if chunks:
        lengths = [chunk.length for chunk in chunks]
        languages = Counter(chunk.lang for chunk in chunks)
        total_chars = sum(lengths)
        language_text = ", ".join(
            f"{lang}={count}"
            for lang, count in sorted(languages.items())
        )
    else:
        lengths = [0]
        total_chars = 0
        language_text = "-"

    top_terms = sorted(
        index.df.items(),
        key=lambda item: (-item[1], item[0]),
    )[:10]
    terms_text = ", ".join(
        f"{term}({count})" for term, count in top_terms
    ) or "-"

    lines = [
        "Index statistics",
        f"  files:        {len({chunk.file_path for chunk in chunks})}",
        f"  chunks:       {len(chunks)}",
        f"  characters:   {total_chars}",
        (
            "  chunk length: "
            f"min={min(lengths)} "
            f"median={statistics.median(lengths):.0f} "
            f"mean={statistics.fmean(lengths):.1f} "
            f"max={max(lengths)}"
        ),
        f"  languages:    {language_text}",
        (
            "  BM25:         "
            f"k1={index.k1:.2f} b={index.b:.2f} "
            f"n_chunks={index.n_chunks} "
            f"avgdl={index.avgdl:.2f} "
            f"vocabulary={len(index.postings)}"
        ),
        f"  top terms:    {terms_text}",
    ]
    return "\n".join(lines)


def format_chunk_report(
    chunks: Sequence[Chunk],
    *,
    index: BM25Index | None = None,
    limit: int | None = 20,
    preview_width: int = 72,
) -> str:
    """Format chunk spans and previews as a readable table.

    Args:
        chunks: Chunks to display.
        index: Optional BM25 index used to show each chunk token count.
        limit: Maximum number of chunks shown. ``None`` shows all.
        preview_width: Maximum preview characters per chunk.

    Returns:
        A plain-text table, or a short message when there are no chunks.
    """
    if not chunks:
        return "Chunks\n  (none)"

    shown = chunks if limit is None else chunks[: max(limit, 0)]
    lines = [
        "Chunks",
        "    #  chars  tokens  lang      span           symbol / breadcrumb",
    ]
    for position, chunk in enumerate(shown):
        tokens = "-"
        if index is not None and position < len(index.doc_lengths):
            tokens = str(index.doc_lengths[position])
        label = chunk.symbol or chunk.breadcrumb or "-"
        span = f"{chunk.first}:{chunk.last}"
        lines.append(
            f"{position:>5}  {chunk.length:>5}  {tokens:>6}  "
            f"{chunk.lang:<9} {span:<14} {label}"
        )
        lines.append(f"       {chunk.file_path}")
        lines.append(f"       {preview_text(chunk.text, width=preview_width)}")

    hidden = len(chunks) - len(shown)
    if hidden > 0:
        lines.append(f"       ... {hidden} more chunk(s) not shown")
    return "\n".join(lines)


def format_query_report(
    chunks: Sequence[Chunk],
    index: BM25Index,
    tokenizer: Tokenizer,
    query: str,
    *,
    k: int = 5,
    preview_width: int = 72,
) -> str:
    """Format the tokenised query and its BM25 top-k ranking."""
    tokens = tokenizer.tokenize_query(query)
    lines = [
        "BM25 query",
        f"  query:  {query!r}",
        f"  tokens: {' '.join(tokens) if tokens else '(empty)'}",
    ]
    if not tokens or k <= 0:
        lines.append("  (no results)")
        return "\n".join(lines)

    results = index.search(tokens, k)
    if not results:
        lines.append("  (no matching chunks)")
        return "\n".join(lines)

    lines.append("  rank  score     chunk  span           preview")
    for rank, (chunk_index, score) in enumerate(results, start=1):
        chunk = chunks[chunk_index]
        lines.append(
            f"  {rank:>4}  {score:>8.4f}  {chunk_index:>5}  "
            f"{chunk.first}:{chunk.last:<6} "
            f"{preview_text(chunk.text, width=preview_width)}"
        )
    return "\n".join(lines)


def build_preview_report(
    path: str | Path,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    limit: int = 20,
    query: str | None = None,
    k: int = 5,
    max_files: int | None = None,
) -> str:
    """Build a full visual report for one file or a corpus directory.

    Args:
        path: File or corpus directory to inspect.
        max_chunk_size: Maximum characters per emitted chunk.
        limit: Maximum number of chunks displayed.
        query: Optional query used to show the BM25 ranking.
        k: Number of ranking results to show.
        max_files: Optional directory file limit for quick previews.

    Returns:
        A multi-section plain-text report.
    """
    chunks = collect_chunks(
        path,
        max_chunk_size=max_chunk_size,
        max_files=max_files,
    )
    tokenizer = Tokenizer()
    index = BM25Index.from_chunks(chunks, tokenizer)

    sections = [
        f"Indexing preview: {Path(path)}",
        f"max_chunk_size:   {max_chunk_size}",
        "",
        format_index_summary(chunks, index),
        "",
        format_chunk_report(chunks, index=index, limit=limit),
    ]
    if query is not None:
        sections.extend([
            "",
            format_query_report(chunks, index, tokenizer, query, k=k),
        ])
    return "\n".join(sections)
