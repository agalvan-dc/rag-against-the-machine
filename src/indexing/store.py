"""Persistence and validation of the index.

Writes ``chunks.jsonl``, the BM25 postings, the optional embeddings and a
``manifest.json`` containing the index version, chunking/BM25 parameters,
per-file hashes and aggregate statistics. Writes are atomic (temporary
location followed by ``os.replace``) so an interrupted run never leaves a
half-written index.

Loading validates the version, chunk count and corpus fingerprint and raises
actionable errors for missing or corrupt indexes instead of tracebacks.

Used by: ``src.indexing.indexer``, ``src.indexing.inspection``,
``src.retrieval.retriever`` and ``src.pipeline``.
"""
