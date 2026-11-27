"""Corpus ingestion and lexical index construction.

Coordinates the mandatory indexing phase: deterministic corpus walking,
Python/Markdown/text chunking, code-aware tokenisation, BM25 construction and
atomic persistence. Optional semantic embeddings and incremental reindexing
live in separate modules and stay disabled unless explicitly requested.

Public entry points are orchestrated by ``src.indexing.indexer``; the CLI only
calls that layer.
"""

from __future__ import annotations

from .corpus import (
    PreparedCorpus,
    chunk_and_tokenize,
    chunker_for_path,
    collect_chunks,
    prepare_corpus,
)
from .lexical import BM25Index
from .store import (
    BM25_FILE,
    CHUNKER_VERSION,
    CHUNKS_FILE,
    FORMAT_VERSION,
    MANIFEST_FILE,
    ArtifactInfo,
    FileFingerprint,
    IndexManifest,
    IndexStore,
    LoadedIndex,
    compute_fingerprint,
    fingerprint_file,
    hash_file,
)
from .tokenizer import TOKENIZER_VERSION, Tokenizer
from .walker import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_TEXT_EXTENSIONS,
    CorpusFile,
    CorpusWalker,
)

__all__ = [
    "BM25Index",
    "BM25_FILE",
    "CHUNKER_VERSION",
    "CHUNKS_FILE",
    "CorpusFile",
    "CorpusWalker",
    "DEFAULT_IGNORED_DIRS",
    "DEFAULT_TEXT_EXTENSIONS",
    "FORMAT_VERSION",
    "FileFingerprint",
    "ArtifactInfo",
    "IndexManifest",
    "IndexStore",
    "LoadedIndex",
    "MANIFEST_FILE",
    "TOKENIZER_VERSION",
    "PreparedCorpus",
    "Tokenizer",
    "chunk_and_tokenize",
    "chunker_for_path",
    "collect_chunks",
    "prepare_corpus",
    "compute_fingerprint",
    "fingerprint_file",
    "hash_file",
]
