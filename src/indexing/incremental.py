"""Bonus 3: incremental indexing.

Compares the per-file hashes stored in the manifest with the current corpus,
detects added, modified and deleted files and tells the indexer which chunks
must be re-chunked, re-tokenised and re-scored. The remaining postings are
reused so a one-file change does not rebuild the whole index.

Enabled with ``index --incremental``. A full rebuild must always be available
and produce the same result.

Used by: ``src.indexing.indexer`` and ``tests.test_incremental``.
"""
