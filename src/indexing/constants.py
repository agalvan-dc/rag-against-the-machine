"""Shared constants for the on-disk index layout.

Keeping the names and versions in one module lets the manifest, the artifact
serialisers and :class:`~src.indexing.store.IndexStore` agree without importing
each other in a cycle.
"""

from __future__ import annotations

FORMAT_VERSION = 1
"""Version of the on-disk layout. Increment when a stored field changes."""

CHUNKER_VERSION = 1
"""Version of the chunking strategies, mixed into the fingerprint."""

CHUNKS_FILE = "chunks.jsonl"
"""File holding one exact chunk span per line."""

BM25_FILE = "bm25.json.gz"
"""File holding the gzip-compressed BM25 index."""

MANIFEST_FILE = "manifest.json"
"""File describing the generation; written last and used as commit marker."""
