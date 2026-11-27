"""Tests for the read-only indexing preview helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.chunking import MarkdownChunker, PythonChunker, TextChunker
from src.indexing.indexer import Indexer
from src.indexing.inspection import (
    build_preview_report,
    chunker_for_path,
    collect_chunks,
    find_chunk,
    format_chunk_detail,
    format_chunk_report,
    format_index_summary,
    format_query_report,
    format_stored_index_summary,
    preview_text,
)
from src.indexing.lexical import BM25Index
from src.indexing.store import IndexStore
from src.indexing.tokenizer import Tokenizer

PYTHON_SOURCE = (
    "# module header\n"
    "\n"
    "import os\n"
    "\n"
    "\n"
    "def first():\n"
    "    return os.name\n"
    "\n"
    "\n"
    "def second():\n"
    "    return 2\n"
)


def _write_python_file(tmp_path: Path) -> Path:
    target = tmp_path / "sample.py"
    target.write_text(PYTHON_SOURCE, encoding="utf-8")
    return target


def _write_text_file(tmp_path: Path) -> Path:
    target = tmp_path / "sample.txt"
    target.write_text("alpha alpha alpha\n\nbeta beta beta\n", encoding="utf-8")
    return target


def test_chunker_for_path_matches_the_file_type() -> None:
    """Each extension selects the same chunker the indexer would use."""
    assert isinstance(chunker_for_path("module.py"), PythonChunker)
    assert isinstance(chunker_for_path("README.md"), MarkdownChunker)
    assert isinstance(chunker_for_path("notes.markdown"), MarkdownChunker)
    assert isinstance(chunker_for_path("requirements.txt"), TextChunker)
    assert isinstance(chunker_for_path("kernel.CU"), TextChunker)


def test_chunker_for_path_honours_the_size_limit() -> None:
    """The requested chunk size reaches the selected chunker."""
    chunker = chunker_for_path("module.py", max_chunk_size=400)

    assert chunker.max_chunk_size == 400


def test_collect_chunks_for_one_file_keeps_exact_spans(tmp_path: Path) -> None:
    """A single file is chunked in memory with exact, bounded spans."""
    target = _write_python_file(tmp_path)

    chunks = collect_chunks(target, max_chunk_size=60)

    assert chunks
    assert chunks[0].first == 0
    assert chunks[-1].last == len(PYTHON_SOURCE)
    assert all(
        chunk.text == PYTHON_SOURCE[chunk.first:chunk.last]
        for chunk in chunks
    )
    assert all(chunk.length <= 60 for chunk in chunks)
    assert {chunk.symbol for chunk in chunks} >= {"first", "second"}


def test_collect_chunks_for_a_directory_is_deterministic(tmp_path: Path) -> None:
    """Directory traversal uses the walker order and honours ``max_files``."""
    (tmp_path / "a.py").write_text("import os\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Title\n\nText.\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("alpha\n\nbeta\n", encoding="utf-8")

    all_chunks = collect_chunks(tmp_path)
    limited = collect_chunks(tmp_path, max_files=2)

    assert {Path(chunk.file_path).name for chunk in all_chunks} == {
        "a.py",
        "b.md",
        "c.txt",
    }
    assert {Path(chunk.file_path).name for chunk in limited} == {
        "a.py",
        "b.md",
    }


def test_collect_chunks_rejects_a_missing_path(tmp_path: Path) -> None:
    """A missing file fails with a clear error instead of an empty report."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        collect_chunks(tmp_path / "missing.py")


def test_collect_chunks_rejects_a_directory_without_indexable_files(
    tmp_path: Path,
) -> None:
    """A directory with only unsupported files raises ``ValueError``."""
    (tmp_path / "notes.unknown").write_text("text\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No indexable files"):
        collect_chunks(tmp_path)


def test_preview_text_collapses_and_truncates() -> None:
    """Previews stay on one line and respect the requested width."""
    assert preview_text("alpha\n\tbeta   gamma", width=40) == "alpha beta gamma"

    shortened = preview_text("x" * 100, width=10)

    assert len(shortened) == 10
    assert shortened.endswith("...")


def test_format_index_summary_reports_corpus_and_bm25(tmp_path: Path) -> None:
    """The summary exposes file, chunk and BM25 statistics."""
    chunks = collect_chunks(_write_python_file(tmp_path))
    index = BM25Index.from_chunks(chunks, Tokenizer())

    report = format_index_summary(chunks, index)

    assert "Index statistics" in report
    assert "files:        1" in report
    assert f"chunks:       {len(chunks)}" in report
    assert "BM25:" in report
    assert "k1=1.50" in report
    assert f"n_chunks={len(chunks)}" in report
    assert "vocabulary=" in report


def test_format_index_summary_handles_an_empty_corpus() -> None:
    """An empty corpus still produces a readable summary."""
    report = format_index_summary([], BM25Index())

    assert "files:        0" in report
    assert "chunks:       0" in report
    assert "languages:    -" in report


def test_format_index_summary_prefers_the_manifest_file_count(
    tmp_path: Path,
) -> None:
    """An explicit file count wins over the distinct chunk paths."""
    chunks = collect_chunks(_write_python_file(tmp_path))
    index = BM25Index.from_chunks(chunks, Tokenizer())

    report = format_index_summary(chunks, index, n_files=3)

    assert "files:        3" in report


def test_format_chunk_report_shows_spans_and_truncates(tmp_path: Path) -> None:
    """Chunk rows show spans, paths and a truncation notice."""
    chunks = collect_chunks(_write_python_file(tmp_path), max_chunk_size=60)
    index = BM25Index.from_chunks(chunks, Tokenizer())

    report = format_chunk_report(chunks, index=index, limit=1)

    assert "symbol / breadcrumb" in report
    assert f"{chunks[0].first}:{chunks[0].last}" in report
    assert chunks[0].file_path in report
    assert f"... {len(chunks) - 1} more chunk(s) not shown" in report


def test_format_chunk_report_handles_no_chunks() -> None:
    """An empty sequence is reported explicitly."""
    assert format_chunk_report([]) == "Chunks\n  (none)"


def test_format_query_report_ranks_the_matching_chunk(tmp_path: Path) -> None:
    """The BM25 preview shows the query, its tokens and the top span."""
    source = "alpha alpha alpha\n\nbeta beta beta\n"
    target = _write_text_file(tmp_path)
    chunks = collect_chunks(target, max_chunk_size=30)
    tokenizer = Tokenizer()
    index = BM25Index.from_chunks(chunks, tokenizer)

    report = format_query_report(
        chunks,
        index,
        tokenizer,
        "alpha",
        k=1,
    )

    assert "BM25 query" in report
    assert "query:  'alpha'" in report
    assert "tokens: alpha" in report
    assert "rank  score" in report
    assert f"{chunks[0].first}:{chunks[0].last}" in report
    assert source[chunks[0].first:chunks[0].last].startswith("alpha")


def test_format_query_report_handles_empty_and_unknown_queries(
    tmp_path: Path,
) -> None:
    """Empty, unknown and zero-k queries produce messages, not tracebacks."""
    chunks = collect_chunks(_write_text_file(tmp_path), max_chunk_size=30)
    tokenizer = Tokenizer()
    index = BM25Index.from_chunks(chunks, tokenizer)

    empty = format_query_report(chunks, index, tokenizer, "")
    unknown = format_query_report(chunks, index, tokenizer, "gamma")
    zero_k = format_query_report(chunks, index, tokenizer, "alpha", k=0)

    assert "(no results)" in empty
    assert "(no matching chunks)" in unknown
    assert "(no results)" in zero_k


def test_build_preview_report_has_all_sections(tmp_path: Path) -> None:
    """The full report combines statistics, chunks and the BM25 ranking."""
    target = _write_text_file(tmp_path)

    report = build_preview_report(
        target,
        max_chunk_size=30,
        limit=1,
        query="alpha",
        k=1,
    )

    assert report.startswith("Indexing preview:")
    assert "max_chunk_size:   30" in report
    assert "Index statistics" in report
    assert "Chunks" in report
    assert "more chunk(s) not shown" in report
    assert "BM25 query" in report


def test_build_preview_report_omits_the_query_section_by_default(
    tmp_path: Path,
) -> None:
    """Without a query the report stops after the chunk table."""
    report = build_preview_report(_write_python_file(tmp_path))

    assert "Index statistics" in report
    assert "Chunks" in report
    assert "BM25 query" not in report


def test_build_preview_report_propagates_missing_paths(tmp_path: Path) -> None:
    """A missing path reaches the caller as ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        build_preview_report(tmp_path / "missing.md")


def test_find_chunk_by_id_and_offset(tmp_path: Path) -> None:
    """The helper resolves both the stable id and a character offset."""
    chunks = collect_chunks(_write_python_file(tmp_path), max_chunk_size=60)
    chunk = chunks[0]

    assert find_chunk(chunks, chunk_id=chunk.chunk_id) == chunk
    assert find_chunk(
        chunks,
        path=chunk.file_path,
        offset=chunk.first,
    ) == chunk
    assert find_chunk(chunks, path=chunk.file_path) == chunk


def test_find_chunk_rejects_ambiguous_or_missing_arguments(
    tmp_path: Path,
) -> None:
    """Ambiguous selectors and unknown values fail with clear messages."""
    chunks = collect_chunks(_write_python_file(tmp_path), max_chunk_size=60)
    chunk = chunks[0]

    with pytest.raises(ValueError, match="either"):
        find_chunk(
            chunks,
            chunk_id=chunk.chunk_id,
            path=chunk.file_path,
        )

    with pytest.raises(ValueError, match="Provide chunk_id or path"):
        find_chunk(chunks)

    with pytest.raises(ValueError, match="not found"):
        find_chunk(chunks, chunk_id="chunk-missing")

    with pytest.raises(ValueError, match="No chunks stored"):
        find_chunk(chunks, path="missing.py")

    with pytest.raises(ValueError, match="not inside any chunk"):
        find_chunk(
            chunks,
            path=chunk.file_path,
            offset=chunk.last + 10_000,
        )


def test_format_chunk_detail_has_header_and_raw_modes(tmp_path: Path) -> None:
    """The detailed view exposes the span; raw returns only the text."""
    chunks = collect_chunks(_write_python_file(tmp_path), max_chunk_size=60)
    chunk = chunks[0]

    detailed = format_chunk_detail(chunk)
    raw = format_chunk_detail(chunk, raw=True)

    assert chunk.chunk_id in detailed
    assert f"[{chunk.first}, {chunk.last})" in detailed
    assert detailed.endswith(chunk.text)
    assert raw == chunk.text


def test_format_stored_index_summary_reports_the_manifest(
    tmp_path: Path,
) -> None:
    """The stored summary includes fingerprint and corpus statistics."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_python_file(corpus)
    index_dir = tmp_path / "index"
    Indexer(corpus, index_dir, workers=1).index(progress=False)

    loaded = IndexStore(index_dir).load()
    report = format_stored_index_summary(loaded)

    assert "Manifest" in report
    assert loaded.manifest.fingerprint in report
    assert "Index statistics" in report
    assert "BM25:" in report
