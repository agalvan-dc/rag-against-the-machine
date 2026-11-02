"""Bonus 4 tests: query caching.

Planned cases:
- Repeated queries hit the cache and return identical results.
- The cache key includes index fingerprint, query, ``k`` and method.
- Rebuilding the index invalidates entries from the old fingerprint.
- ``--cache`` is opt-in and a cold run still works without the database.
"""
