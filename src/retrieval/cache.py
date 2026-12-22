"""Bonus 4: query and index caching.

Adds an in-memory LRU for repeated queries plus a small SQLite cache stored
under the index directory. Cache keys combine the index fingerprint, query,
``k`` and retrieval method, so changing the corpus or parameters invalidates
old entries automatically. Caching is opt-in through ``--cache`` and must not
change ranking results.

Used by: ``src.retrieval.retriever`` and ``tests.test_cache``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models import MinimalSource

CACHE_DB = "query_cache.sqlite"


class QueryCache:
    """Small fingerprint-aware cache for retrieval results."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        enabled: bool = False,
        max_memory_items: int = 128,
    ) -> None: ...

    def make_key(
        self,
        *,
        fingerprint: str,
        query: str,
        k: int,
        method: str,
    ) -> str: ...

    def get(self, key: str) -> list[MinimalSource] | None: ...

    def set(self, key: str, sources: list[MinimalSource]) -> None: ...

    def clear(self) -> None: ...

    def stats(self) -> dict[str, Any]: ...
