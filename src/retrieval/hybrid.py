"""Bonus 2: hybrid lexical + semantic retrieval.

Combines the BM25 ranking and the embedding ranking with Reciprocal Rank
Fusion (``k = 60``) into one ordered list. Enabled with ``--method hybrid``;
the default ``--method lexical`` path must not import the embedding model or
load ``embeddings.npy``.

Used by: ``src.retrieval.retriever`` and ``tests.test_hybrid``.
"""

from __future__ import annotations

from typing import Sequence

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    limit: int | None = None,
) -> list[tuple[int, float]]:
    """Fuse ranked chunk-id lists with Reciprocal Rank Fusion."""
    raise NotImplementedError("Bonus 2: hybrid retrieval is not implemented yet")


def fuse_lexical_semantic(
    lexical: Sequence[tuple[int, float]],
    semantic: Sequence[tuple[int, float]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    limit: int | None = None,
) -> list[tuple[int, float]]:
    """Combine lexical and semantic rankings into one ordered list."""
    raise NotImplementedError("Bonus 2: hybrid retrieval is not implemented yet")
