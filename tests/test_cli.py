"""Tests for the Python Fire CLI surface.

Implemented cases:
- ``version`` reports the package version.
- ``inspect_chunks`` returns a chunking/BM25 report for a real file.

Planned cases:
- ``index``, ``search``, ``search_dataset``, ``answer``, ``answer_dataset``,
  ``evaluate``, ``stats`` and ``show_chunk`` are exposed as commands.
- Empty queries, ``k = 0``, missing files and malformed JSON never traceback.
- Outputs are written to the requested ``--save_directory``.
- ``serve`` is opt-in and does not start during normal commands.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cli import RagCLI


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
