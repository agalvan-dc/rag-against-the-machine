"""Bonus 3: incremental indexing.

Compares the per-file hashes stored in the manifest with the current corpus,
detects added, modified and deleted files and tells the indexer which chunks
must be re-chunked, re-tokenised and re-scored. The remaining postings are
reused so a one-file change does not rebuild the whole index.

Enabled with ``index --incremental``. A full rebuild must always be available
and produce the same result.

Used by: ``src.indexing.indexer`` and ``tests.test_incremental``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.indexing.manifest import IndexManifest

if TYPE_CHECKING:
    from src.indexing.indexer import IndexResult


@dataclass(frozen=True, slots=True)
class IndexDelta:
    """File-level changes between a manifest and the current corpus."""

    added: list[str]
    modified: list[str]
    deleted: list[str]
    unchanged: list[str]

    @property
    def has_changes(self) -> bool:
        raise NotImplementedError(
            "Bonus 3: incremental indexing is not implemented yet"
        )


def plan_incremental_update(
    manifest: IndexManifest,
    corpus_dir: str | Path,
) -> IndexDelta:
    raise NotImplementedError("Bonus 3: incremental indexing is not implemented yet")


def apply_incremental_update(
    *,
    manifest: IndexManifest,
    corpus_dir: str | Path,
    index_dir: str | Path,
    max_chunk_size: int = 2000,
) -> "IndexResult":
    raise NotImplementedError("Bonus 3: incremental indexing is not implemented yet")
