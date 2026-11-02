"""Lexical retrieval: BM25 index construction and scoring.

Implements BM25 over a pure-Python inverted index: per-chunk term frequencies,
document lengths, document frequencies, average document length and
precomputed IDF. Also exposes query scoring with the ``k1`` and ``b``
parameters stored in the manifest. No external BM25 library is used, which
keeps tokenisation, field weights, persistence and incremental updates under
our control.

Used by: ``src.indexing.indexer`` (build) and ``src.retrieval.retriever``
(query).
"""
