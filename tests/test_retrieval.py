"""Tests for single-query and batch retrieval.

Planned cases:
- Top-k ranking is deterministic on a toy index.
- No source exceeds 2000 characters and every span is valid.
- ``file_path`` is emitted verbatim with the corpus prefix.
- Empty/nonsense queries and ``k = 0`` return empty lists.
- The same query repeated returns the same ranking.
"""
