"""Bonus 4: query and index caching.

Adds an in-memory LRU for repeated queries plus a small SQLite cache stored
under the index directory. Cache keys combine the index fingerprint, query,
``k`` and retrieval method, so changing the corpus or parameters invalidates
old entries automatically. Caching is opt-in through ``--cache`` and must not
change ranking results.

Used by: ``src.retrieval.retriever`` and ``tests.test_cache``.
"""
