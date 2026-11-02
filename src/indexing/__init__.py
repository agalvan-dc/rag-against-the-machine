"""Corpus ingestion and lexical index construction.

Coordinates the mandatory indexing phase: deterministic corpus walking,
Python/Markdown/text chunking, code-aware tokenisation, BM25 construction and
atomic persistence. Optional semantic embeddings and incremental reindexing
live in separate modules and stay disabled unless explicitly requested.

Public entry points are orchestrated by ``src.indexing.indexer``; the CLI only
calls that layer.
"""
