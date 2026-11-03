"""Corpus ingestion and lexical index construction.

Coordinates the mandatory indexing phase: deterministic corpus walking,
Python/Markdown/text chunking, code-aware tokenisation, BM25 construction and
atomic persistence. Optional semantic embeddings and incremental reindexing
live in separate modules and stay disabled unless explicitly requested.

Public entry points are orchestrated by ``src.indexing.indexer``; the CLI only
calls that layer.
"""

from __future__ import annotations

from .tokenizer import Tokenizer
from .walker import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_TEXT_EXTENSIONS,
    CorpusFile,
    CorpusWalker,
)

__all__ = [
    "CorpusFile",
    "CorpusWalker",
    "DEFAULT_IGNORED_DIRS",
    "DEFAULT_TEXT_EXTENSIONS",
    "Tokenizer",
]
