"""Top-k lexical retrieval.

Tokenises the query with the same tokenizer used at indexing time, scores the
BM25 postings, maps the best chunks to ``MinimalSource`` records and selects
the best ``k`` sources. Handles empty queries, ``k = 0``, nonsense queries and
a missing index gracefully, always returning valid ``MinimalSource`` objects
or an empty list.

The index is loaded lazily once per instance: a batch of questions shares one
load instead of rereading the persisted generation for every query. Optional
diversification, hybrid ranking and caching live in separate modules.

Used by: ``src.cli`` (single ``search``), ``src.pipeline`` (batch
``search_dataset``), ``src.generation`` and ``src.api``.
"""

from __future__ import annotations

from pathlib import Path

from src.chunking import MAX_CHUNK_SIZE, Chunk
from src.config import DEFAULT_INDEX_DIR
from src.indexing.store import IndexStore, LoadedIndex
from src.indexing.tokenizer import Tokenizer
from src.models import MinimalSource


class Retriever:
    """Single-query lexical retrieval over a persisted index generation.

    Construction is pure configuration: no file is read until the first
    non-degenerate call to :meth:`search`. Inject a ``LoadedIndex`` with
    :meth:`from_loaded` when the caller (or a test) already holds one.

    Attributes:
        index_dir: Directory holding the persisted index generation.
        tokenizer: Shared tokenizer used for both query and index terms.
        max_chunk_size: Defensive cap enforced on every emitted source.
        max_per_file: Reserved for the diversification phase; validated here
            but not applied by the basic lexical path.
        pool_multiplier: Number of extra BM25 candidates requested per ``k``
            so deduplication and later grouping cannot starve the top-k.
        _loaded: Cached generation, populated by :meth:`_ensure_loaded`.
    """

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        *,
        tokenizer: Tokenizer | None = None,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        max_per_file: int | None = None,
        pool_multiplier: int = 10,
    ) -> None:
        """Validate the configuration and store it without touching disk.

        Args:
            index_dir: Directory that contains the index generation.
            tokenizer: Tokenizer matching the one used at indexing time.
                Defaults to :class:`Tokenizer` with its standard rules.
            max_chunk_size: Maximum characters allowed per source, from 1 to
                ``MAX_CHUNK_SIZE`` (2000).
            max_per_file: Optional per-file result cap for later phases.
            pool_multiplier: Candidate pool size per requested result, at
                least 1.

        Raises:
            ValueError: If any configuration value is out of range.
        """
        if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
            )
        if max_per_file is not None and max_per_file < 1:
            raise ValueError("max_per_file must be at least 1 when provided.")
        if pool_multiplier < 1:
            raise ValueError("pool_multiplier must be at least 1.")

        self.index_dir = Path(index_dir).expanduser()
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        self.max_chunk_size = max_chunk_size
        self.max_per_file = max_per_file
        self.pool_multiplier = pool_multiplier
        self._loaded: LoadedIndex | None = None

    @classmethod
    def from_loaded(
        cls,
        loaded: LoadedIndex,
        *,
        tokenizer: Tokenizer | None = None,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        max_per_file: int | None = None,
        pool_multiplier: int = 10,
    ) -> Retriever:
        """Build a retriever around an already-loaded generation.

        The instance is configured exactly as by :meth:`__init__`, then the
        supplied generation is cached, so :meth:`search` never reads disk.
        This is the injection point used by unit tests and by callers that
        already hold a ``LoadedIndex``.

        Args:
            loaded: Validated chunks, BM25 index and manifest.
            tokenizer: Optional tokenizer matching the index.
            max_chunk_size: Defensive cap for emitted sources.
            max_per_file: Optional per-file cap for later phases.
            pool_multiplier: Candidate pool size per requested result.

        Returns:
            A retriever backed by ``loaded``.
        """
        retriever = cls(
            tokenizer=tokenizer,
            max_chunk_size=max_chunk_size,
            max_per_file=max_per_file,
            pool_multiplier=pool_multiplier,
        )
        retriever._loaded = loaded
        return retriever

    def search(self, query: str, k: int = 5) -> list[MinimalSource]:
        """Return at most ``k`` sources ranked by lexical BM25 score.

        Args:
            query: Raw user question.
            k: Maximum number of sources. Zero returns an empty list; a
                negative value is a caller error.

        Returns:
            Unique ``MinimalSource`` records with verbatim logical paths and
            spans no longer than ``max_chunk_size``.

        Raises:
            ValueError: If ``k`` is negative or a candidate chunk violates
                the span/size invariants.
            FileNotFoundError: If the index is missing when it is first
                needed.
        """
        if k < 0:
            raise ValueError("k must be non-negative.")
        if k == 0 or not query.strip():
            return []

        tokens = self.tokenizer.tokenize_query(query)
        if not tokens:
            return []

        loaded = self._ensure_loaded()
        pool = min(len(loaded.chunks), max(k, k * self.pool_multiplier))
        if pool <= 0:
            return []

        hits = loaded.bm25.search(tokens, pool)
        sources: list[MinimalSource] = []
        seen: set[tuple[str, int, int]] = set()
        for chunk_index, _score in hits:
            chunk = loaded.chunks[chunk_index]
            key = (chunk.file_path, chunk.first, chunk.last)
            if key in seen:
                continue
            seen.add(key)
            sources.append(self._to_source(chunk))
            if len(sources) >= k:
                break
        return sources

    def _ensure_loaded(self) -> LoadedIndex:
        """Load the generation on first use and cache it for later searches."""
        if self._loaded is None:
            self._loaded = IndexStore(self.index_dir).load()
        return self._loaded

    def _to_source(self, chunk: Chunk) -> MinimalSource:
        """Map a stored chunk to a validated ``MinimalSource`` record."""
        if not 0 <= chunk.first < chunk.last:
            raise ValueError(
                f"Invalid chunk span [{chunk.first}, {chunk.last})."
            )
        if chunk.length > min(self.max_chunk_size, MAX_CHUNK_SIZE):
            raise ValueError(
                f"Chunk length {chunk.length} exceeds max_chunk_size "
                f"{self.max_chunk_size}."
            )
        return MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first,
            last_character_index=chunk.last,
        )
