"""Query-time retrieval over the persisted index.

Loads the lexical index once, tokenises questions, scores chunks, aggregates
overlapping neighbours per file, diversifies the final list and maps chunks to
``MinimalSource`` records. Guarantees at most ``k`` sources, each no longer
than 2000 characters and with the ``file_path`` copied verbatim from the
corpus.

Optional hybrid ranking, query caching and docs/code routing live in separate
modules so the default lexical path stays simple and fast.
"""

from __future__ import annotations

from .retriever import Retriever

__all__ = ["Retriever"]
