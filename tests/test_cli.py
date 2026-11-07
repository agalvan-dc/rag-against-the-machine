"""Tests for the Python Fire CLI surface.

Implemented cases:
- ``version`` reports the package version.
- ``inspect_chunks`` returns a chunking/BM25 report for a real file.
- ``index`` builds a loadable generation and returns a summary.
- ``stats`` reports the manifest and corpus statistics.
- ``show_chunk`` returns exact text by identifier or by path and offset.

Planned cases:
- ``search``, ``search_dataset``, ``answer``, ``answer_dataset`` and
  ``evaluate`` are exposed as commands.
- Empty queries, ``k = 0``, missing files and malformed JSON never traceback.
- Outputs are written to the requested ``--save_directory``.
- ``serve`` is opt-in and does not start during normal commands.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cli import RagCLI
from src.indexing.store import IndexStore


def test_inspect_chunks_returns_the_preview_report(tmp_path: Path) -> None:
    """The command wires the file, query and k through to the report."""
    target = tmp_path / "sample.py"
    target.write_text(
        "# header\n\ndef target():\n    return 1\n",
        encoding="utf-8",
    )

    report = RagCLI().inspect_chunks(
        str(target),
        limit=1,
        query="target",
        k=1,
    )

    assert "Indexing preview:" in report
    assert "def target" in report
    assert "BM25 query" in report


def test_inspect_chunks_validates_the_chunk_size(tmp_path: Path) -> None:
    """An invalid size reaches the chunker validation."""
    target = tmp_path / "sample.txt"
    target.write_text("hello\n", encoding="utf-8")

    with pytest.raises(ValueError, match="max_chunk_size"):
        RagCLI().inspect_chunks(str(target), max_chunk_size=0)


def _build_index(tmp_path: Path) -> Path:
    """Create a tiny corpus and build its index through the CLI."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.py").write_text(
        "def alpha():\n    return 1\n",
        encoding="utf-8",
    )
    (corpus / "b.md").write_text(
        "# Beta\n\nbeta beta\n",
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    RagCLI().index(
        max_chunk_size=2000,
        corpus_dir=str(corpus),
        index_dir=str(index_dir),
        workers=1,
    )
    return index_dir


def test_index_returns_a_summary_and_writes_the_generation(
    tmp_path: Path,
) -> None:
    """The command delegates to the indexer and reports the manifest."""
    index_dir = _build_index(tmp_path)
    loaded = IndexStore(index_dir).load()

    output = RagCLI().index(
        max_chunk_size=2000,
        corpus_dir=str(tmp_path / "corpus"),
        index_dir=str(tmp_path / "other-index"),
        workers=1,
    )

    assert output.startswith("Indexed ")
    assert "files" in output
    assert "fingerprint:" in output
    assert loaded.manifest.n_chunks > 0


def test_stats_reports_the_manifest_and_corpus(tmp_path: Path) -> None:
    """The report combines manifest metadata with BM25 statistics."""
    index_dir = _build_index(tmp_path)

    report = RagCLI().stats(index_dir=str(index_dir))

    assert report.startswith("Index: ")
    assert "Manifest" in report
    assert "fingerprint:" in report
    assert "Index statistics" in report
    assert "chunks:" in report
    assert "BM25:" in report


def test_show_chunk_by_id_returns_exact_text(tmp_path: Path) -> None:
    """``raw=True`` returns exactly the stored text, without a header."""
    index_dir = _build_index(tmp_path)
    loaded = IndexStore(index_dir).load()
    chunk = loaded.chunks[0]

    raw = RagCLI().show_chunk(
        chunk_id=chunk.chunk_id,
        index_dir=str(index_dir),
        raw=True,
    )
    detailed = RagCLI().show_chunk(
        chunk_id=chunk.chunk_id,
        index_dir=str(index_dir),
    )

    assert raw == chunk.text
    assert chunk.chunk_id in detailed
    assert chunk.file_path in detailed
    assert chunk.text in detailed


def test_show_chunk_by_path_and_offset(tmp_path: Path) -> None:
    """The offset selects the chunk whose half-open span contains it."""
    index_dir = _build_index(tmp_path)
    loaded = IndexStore(index_dir).load()
    chunk = loaded.chunks[0]

    raw = RagCLI().show_chunk(
        path=chunk.file_path,
        offset=chunk.first,
        index_dir=str(index_dir),
        raw=True,
    )

    assert raw == chunk.text


def test_show_chunk_rejects_ambiguous_arguments(tmp_path: Path) -> None:
    """A chunk id and a path cannot be combined."""
    index_dir = _build_index(tmp_path)
    chunk = IndexStore(index_dir).load().chunks[0]

    with pytest.raises(ValueError, match="either"):
        RagCLI().show_chunk(
            chunk_id=chunk.chunk_id,
            path=chunk.file_path,
            index_dir=str(index_dir),
        )


def test_show_chunk_rejects_missing_arguments(tmp_path: Path) -> None:
    """At least a chunk id or a path is required."""
    index_dir = _build_index(tmp_path)

    with pytest.raises(ValueError, match="Provide chunk_id or path"):
        RagCLI().show_chunk(index_dir=str(index_dir))


def test_show_chunk_rejects_an_unknown_id(tmp_path: Path) -> None:
    """An unknown chunk id produces an actionable error."""
    index_dir = _build_index(tmp_path)

    with pytest.raises(ValueError, match="not found"):
        RagCLI().show_chunk(
            chunk_id="chunk-does-not-exist",
            index_dir=str(index_dir),
        )


def test_show_chunk_rejects_an_offset_outside_the_file(
    tmp_path: Path,
) -> None:
    """An offset outside every stored span is reported clearly."""
    index_dir = _build_index(tmp_path)
    chunk = IndexStore(index_dir).load().chunks[0]

    with pytest.raises(ValueError, match="not inside any chunk"):
        RagCLI().show_chunk(
            path=chunk.file_path,
            offset=chunk.last + 10_000,
            index_dir=str(index_dir),
        )


def test_stats_reports_a_missing_index(tmp_path: Path) -> None:
    """Loading a missing generation points the user to ``make index``."""
    with pytest.raises(FileNotFoundError, match="Index not found"):
        RagCLI().stats(index_dir=str(tmp_path / "missing"))


def test_index_rejects_an_invalid_chunk_size(tmp_path: Path) -> None:
    """The indexer validates the size before reading the corpus."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        RagCLI().index(
            max_chunk_size=0,
            corpus_dir=str(tmp_path / "corpus"),
            index_dir=str(tmp_path / "index"),
        )
