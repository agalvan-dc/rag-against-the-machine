"""Bonus 1: semantic embeddings with a lightweight CPU model.

Builds ``embeddings.npy`` and the matching chunk-id list next to the lexical
index using ``sentence-transformers`` and ``all-MiniLM-L6-v2``. Embeddings are
opt-in through ``index --semantic`` and must never slow down or alter the
mandatory lexical-only index.

Used by: ``src.indexing.indexer`` (build) and ``src.retrieval.hybrid``
(query). The import is lazy so the default pipeline never loads the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.chunking import Chunk

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_FILE = "embeddings.npy"
EMBEDDING_IDS_FILE = "embeddings_ids.json"


class SemanticIndex:
    """CPU sentence embeddings aligned to the lexical chunk order."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = 32,
        device: str = "cpu",
    ) -> None: ...

    def encode_texts(self, texts: list[str]) -> Any: ...

    def build(self, chunks: list[Chunk]) -> "SemanticIndex": ...

    def save(self, index_dir: str | Path) -> tuple[Path, Path]: ...

    @classmethod
    def load(cls, index_dir: str | Path) -> "SemanticIndex": ...

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]: ...
