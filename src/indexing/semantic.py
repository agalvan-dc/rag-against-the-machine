"""Bonus 1: semantic embeddings with a lightweight CPU model.

Builds ``embeddings.npy`` and the matching chunk-id list next to the lexical
index using ``sentence-transformers`` and ``all-MiniLM-L6-v2``. Embeddings are
opt-in through ``index --semantic`` and must never slow down or alter the
mandatory lexical-only index.

Used by: ``src.indexing.indexer`` (build) and ``src.retrieval.hybrid``
(query). The import is lazy so the default pipeline never loads the model.
"""
