"""Top-k lexical retrieval.

Tokenises the query with the same tokenizer used at indexing time, scores the
BM25 postings, optionally boosts path/symbol matches, groups adjacent chunks
from the same file and selects the best ``k`` sources. Handles empty queries,
``k = 0``, nonsense queries and a missing index gracefully, always returning
valid ``MinimalSource`` objects or an empty list.

Used by: ``src.cli`` (single ``search``), ``src.pipeline`` (batch
``search_dataset``), ``src.generation`` and ``src.api``.
"""
