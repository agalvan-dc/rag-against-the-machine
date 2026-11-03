"""Shared helpers used by every stage.

Pure, dependency-light utilities for file I/O, text offsets, path policy and
logging. Keeping them in one package avoids duplicating the subtle parts
(UTF-8 decoding, half-open spans, atomic writes) across chunking, indexing,
retrieval and generation.
"""

from __future__ import annotations

from .io import (
    atomic_write_bytes,
    atomic_write_text,
    ensure_dir,
    read_json,
    read_jsonl,
    read_text,
    write_json,
    write_jsonl,
)
from .text import (
    clamp_span,
    line_starts,
    normalize_unicode,
    pos_to_char,
    sliding_windows,
)

__all__ = [
    "atomic_write_bytes",
    "atomic_write_text",
    "clamp_span",
    "ensure_dir",
    "line_starts",
    "normalize_unicode",
    "pos_to_char",
    "read_json",
    "read_jsonl",
    "read_text",
    "sliding_windows",
    "write_json",
    "write_jsonl",
]
