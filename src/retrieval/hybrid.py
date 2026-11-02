"""Bonus 2: hybrid lexical + semantic retrieval.

Combines the BM25 ranking and the embedding ranking with Reciprocal Rank
Fusion (``k = 60``) into one ordered list. Enabled with ``--method hybrid``;
the default ``--method lexical`` path must not import the embedding model or
load ``embeddings.npy``.

Used by: ``src.retrieval.retriever`` and ``tests.test_hybrid``.
"""
