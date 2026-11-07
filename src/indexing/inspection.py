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

from src.chunking import MAX_CHUNK_SIZE, Chunk
from src.indexing.corpus import chunker_for_path, collect_chunks
from src.indexing.lexical import BM25Index
from src.indexing.store import LoadedIndex
from src.indexing.tokenizer import Tokenizer

__all__ = [
    "build_preview_report",
    "chunker_for_path",
    "collect_chunks",
    "find_chunk",
    "format_chunk_detail",
    "format_chunk_report",
    "format_index_summary",
    "format_query_report",
    "format_stored_index_summary",
    "preview_text",
]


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
    *,
    n_files: int | None = None,
) -> str:
    """Format corpus and BM25 statistics for the preview report.

    Args:
        chunks: Chunks in stored order.
        index: BM25 index built from ``chunks``.
        n_files: Total number of fingerprinted corpus files. When omitted,
            the number of distinct files that produced chunks is used.
            Stored indexes pass ``manifest.n_files`` because a file can be
            fingerprinted yet produce no chunk (empty or unsupported body).

    Returns:
        A plain-text statistics block.
    """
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

    file_count = (
        n_files
        if n_files is not None
        else len({chunk.file_path for chunk in chunks})
    )
    lines = [
        "Index statistics",
        f"  files:        {file_count}",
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


def format_stored_index_summary(loaded: LoadedIndex) -> str:
    """Format manifest metadata plus the chunk and BM25 statistics.

    Args:
        loaded: Validated index loaded from disk.

    Returns:
        A plain-text summary with the fingerprint, build configuration and
        the same corpus/BM25 statistics used by the in-memory preview.
    """
    manifest = loaded.manifest
    tokenizer = manifest.tokenizer
    lines = [
        "Manifest",
        f"  fingerprint:    {manifest.fingerprint}",
        f"  created_at:     {manifest.created_at}",
        f"  format_version: {manifest.format_version}",
        f"  chunker:        v{manifest.chunker_version}",
        f"  max_chunk_size: {manifest.max_chunk_size}",
        (
            "  tokenizer:      "
            f"version={tokenizer.get('version')} "
            f"stemming={tokenizer.get('use_stemming')}"
        ),
        "",
        format_index_summary(
            loaded.chunks,
            loaded.bm25,
            n_files=manifest.n_files,
        ),
    ]
    return "\n".join(lines)


def find_chunk(
    chunks: Sequence[Chunk],
    *,
    chunk_id: str | None = None,
    path: str | None = None,
    offset: int | None = None,
) -> Chunk:
    """Find one stored chunk by identifier or by file and character offset.

    Args:
        chunks: Chunks in their stored index order.
        chunk_id: Stable ``chunk-...`` identifier.
        path: Exact logical corpus path stored in the index.
        offset: Character offset inside ``path``. When omitted, the first
            chunk of the file is returned.

    Returns:
        The matching chunk.

    Raises:
        ValueError: If the arguments are ambiguous, the chunk does not exist
            or the offset falls outside every chunk of the file.
    """
    if chunk_id is not None:
        if path is not None or offset is not None:
            raise ValueError(
                "Use either chunk_id or path/offset, not both."
            )
        for chunk in chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        raise ValueError(f"Chunk '{chunk_id}' not found in the index.")

    if path is None:
        raise ValueError("Provide chunk_id or path.")
    if offset is not None and offset < 0:
        raise ValueError("offset must be non-negative.")

    matches = [chunk for chunk in chunks if chunk.file_path == path]
    if not matches:
        raise ValueError(f"No chunks stored for path '{path}'.")
    if offset is None:
        return matches[0]

    for chunk in matches:
        if chunk.first <= offset < chunk.last:
            return chunk

    raise ValueError(
        f"Offset {offset} is not inside any chunk of '{path}' "
        f"(stored spans {matches[0].first}..{matches[-1].last})."
    )


def format_chunk_detail(chunk: Chunk, *, raw: bool = False) -> str:
    """Format one chunk with its span and metadata.

    Args:
        chunk: Chunk to display.
        raw: Return only ``chunk.text`` when ``True``.

    Returns:
        The exact chunk text, optionally preceded by a metadata header.
    """
    if raw:
        return chunk.text

    lines = [
        f"chunk_id:   {chunk.chunk_id}",
        f"file:       {chunk.file_path}",
        f"span:       [{chunk.first}, {chunk.last}) ({chunk.length} chars)",
        f"lang:       {chunk.lang}",
        f"symbol:     {chunk.symbol or '-'}",
        f"breadcrumb: {chunk.breadcrumb or '-'}",
        "",
    ]
    return "\n".join(lines) + chunk.text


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
