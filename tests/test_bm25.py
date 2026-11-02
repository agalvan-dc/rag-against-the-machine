"""Tests for BM25 index construction and scoring.

Planned cases:
- Postings, document frequencies, lengths and ``avgdl`` match a manual count.
- Scores match a hand-computed BM25 reference on a tiny corpus.
- ``k1`` and ``b`` are persisted in the manifest and honoured on load.
- A term absent from the corpus scores zero without crashing.
- Building the index is deterministic across runs.
"""
