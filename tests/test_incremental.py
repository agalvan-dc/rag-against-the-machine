"""Bonus 3 tests: incremental indexing.

Planned cases:
- An unchanged corpus reuses the existing index.
- Adding, modifying or deleting one file updates only the affected chunks.
- Per-file hashes in the manifest detect changes.
- Incremental and full rebuilds produce the same final index.
"""
