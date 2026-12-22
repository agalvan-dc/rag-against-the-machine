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

import re
import sys
from pathlib import Path
from typing import Any

from src.chunking import MAX_CHUNK_SIZE, Chunk
from src.config import DEFAULT_INDEX_DIR
from src.indexing.store import IndexStore, LoadedIndex
from src.indexing.tokenizer import Tokenizer
from src.models import MinimalSource

_METADATA_TOKEN_WEIGHT = 0.02
"""Bonus por término de la query presente en path, símbolo o breadcrumb."""

_METADATA_STEM_WEIGHT = 0.15
"""Bonus cuando la query menciona el nombre del módulo/archivo."""

_METADATA_BASENAME_WEIGHT = 0.20
"""Bonus cuando la query menciona el nombre completo del archivo."""

_METADATA_SYMBOL_WEIGHT = 0.10
"""Bonus cuando la query menciona la clase o función del chunk."""

_IDENTIFIER_BODY_WEIGHT = 0.10
"""Bonus por identificadores de código presentes en el cuerpo del chunk."""

_IDENTIFIER_RE = re.compile(
    r"^(?=.*[a-zA-Z])(?:[A-Z_a-z0-9]*[_A-Z][A-Z_a-z0-9]*)$"
)
"""Detecta identificadores tipo ``snake_case``, ``CamelCase`` o ``UPPER_CASE``."""

_DEFAULT_CONTEXT_PADDING = 150
"""Caracteres extra a cada lado del chunk para devolver evidencia suficiente."""

DEFAULT_SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
"""Modelo de embeddings CPU usado solo cuando semantic_weight > 0."""

_DEFAULT_SEMANTIC_MAX_CHARS = 1200
"""Caracteres del cuerpo del chunk pasados al codificador semántico."""


class Retriever:
    """Single-query lexical retrieval over a persisted index generation.

    Construction is pure configuration: no file is read until the first
    non-degenerate call to :meth:`search`. Inject a ``LoadedIndex`` with
    :meth:`from_loaded` when the caller (or a test) already holds one.

    Attributes:
        index_dir: Directory holding the persisted index generation.
        tokenizer: Shared tokenizer used for both query and index terms.
        max_chunk_size: Defensive cap enforced on every emitted source.
        max_per_file: Optional per-file result cap applied before returning
            the final ``k`` sources.
        pool_multiplier: Number of extra BM25 candidates requested per ``k``
            so reranking, deduplication and grouping cannot starve the top-k.
        context_padding: Characters added on each side of a selected chunk to
            return a slightly wider evidence window, bounded by the corpus file
            and ``max_chunk_size``.
        semantic_weight: Optional weight for cosine similarity added to the
            normalised lexical rerank score. Zero (default) keeps the pure
            lexical path and never loads the embedding model; a bounded value
            such as 0.3 acts as a general semantic tie-breaker.
        semantic_model: Hugging Face id of the CPU embedding model, loaded
            lazily only when ``semantic_weight > 0``.
        semantic_max_chars: Maximum characters of each chunk body embedded.
        _loaded: Cached generation, populated by :meth:`_ensure_loaded`.
    """

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        *,
        tokenizer: Tokenizer | None = None,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        max_per_file: int | None = None,
        pool_multiplier: int = 20,
        context_padding: int = _DEFAULT_CONTEXT_PADDING,
        semantic_weight: float = 0.0,
        semantic_model: str = DEFAULT_SEMANTIC_MODEL,
        semantic_max_chars: int = _DEFAULT_SEMANTIC_MAX_CHARS,
        semantic_encoder: object | None = None,
    ) -> None:
        """Validate the configuration and store it without touching disk.

        Args:
            index_dir: Directory that contains the index generation.
            tokenizer: Tokenizer matching the one used at indexing time.
                Defaults to :class:`Tokenizer` with its standard rules.
            max_chunk_size: Maximum characters allowed per source, from 1 to
                ``MAX_CHUNK_SIZE`` (2000).
            max_per_file: Optional per-file result cap.
            pool_multiplier: Candidate pool size per requested result, at
                least 1.
            context_padding: Evidence window padding per side, from 0 to
                ``MAX_CHUNK_SIZE``.
            semantic_weight: Cosine rerank weight between 0 and 1; 0 disables
                the semantic pass completely.
            semantic_model: Embedding model used when ``semantic_weight > 0``.
            semantic_max_chars: Character cap for embedded chunk bodies.
            semantic_encoder: Optional encoder injection for tests; must
                expose ``encode(texts, batch_size, normalize_embeddings,
                show_progress_bar)`` returning a 2-D array-like of unit vectors.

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
        if not 0 <= context_padding <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"context_padding must be between 0 and {MAX_CHUNK_SIZE}."
            )
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight must be between 0 and 1.")
        if semantic_max_chars < 1:
            raise ValueError("semantic_max_chars must be at least 1.")

        self.index_dir = Path(index_dir).expanduser()
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        self.max_chunk_size = max_chunk_size
        self.max_per_file = max_per_file
        self.pool_multiplier = pool_multiplier
        self.context_padding = context_padding
        self.semantic_weight = semantic_weight
        self.semantic_model = semantic_model
        self.semantic_max_chars = semantic_max_chars
        self._semantic_encoder = semantic_encoder
        self._loaded: LoadedIndex | None = None
        self._bounds_loaded: LoadedIndex | None = None
        self._bounds_map: dict[str, tuple[int, int]] = {}
        self._embeddings_loaded: LoadedIndex | None = None
        self._embeddings: dict[int, object] = {}

    @classmethod
    def from_loaded(
        cls,
        loaded: LoadedIndex,
        *,
        tokenizer: Tokenizer | None = None,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        max_per_file: int | None = None,
        pool_multiplier: int = 20,
        context_padding: int = _DEFAULT_CONTEXT_PADDING,
        semantic_weight: float = 0.0,
        semantic_model: str = DEFAULT_SEMANTIC_MODEL,
        semantic_max_chars: int = _DEFAULT_SEMANTIC_MAX_CHARS,
        semantic_encoder: object | None = None,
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
            max_per_file: Optional per-file cap.
            pool_multiplier: Candidate pool size per requested result.
            context_padding: Evidence window padding per side.
            semantic_weight: Optional cosine rerank weight (0 disables it).
            semantic_model: Embedding model id for the semantic pass.
            semantic_max_chars: Character cap for embedded chunk bodies.
            semantic_encoder: Optional encoder injection for tests.

        Returns:
            A retriever backed by ``loaded``.
        """
        retriever = cls(
            tokenizer=tokenizer,
            max_chunk_size=max_chunk_size,
            max_per_file=max_per_file,
            pool_multiplier=pool_multiplier,
            context_padding=context_padding,
            semantic_weight=semantic_weight,
            semantic_model=semantic_model,
            semantic_max_chars=semantic_max_chars,
            semantic_encoder=semantic_encoder,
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
        reranked = self._rerank_hits(query, tokens, hits, loaded)
        if self.semantic_weight > 0:
            try:
                reranked = self._apply_semantic(query, hits, reranked, loaded)
            except Exception as exc:
                print(f"warning: semantic rerank disabled: {exc}", file=sys.stderr)
        return self._select_sources(reranked, loaded, k)

    def _get_encoder(self) -> Any:
        """Load the CPU embedding model lazily on first semantic pass."""
        if self._semantic_encoder is None:
            from sentence_transformers import SentenceTransformer

            self._semantic_encoder = SentenceTransformer(
                self.semantic_model, device="cpu"
            )
        return self._semantic_encoder

    def _embed(self, texts: list[str]) -> Any:
        """Return L2-normalised embeddings for ``texts``."""
        encoder = self._get_encoder()
        return encoder.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _semantic_scores(
        self,
        query: str,
        chunk_indices: list[int],
        loaded: LoadedIndex,
    ) -> list[float]:
        """Compute cosine similarity between query and cached chunk vectors."""
        if self._embeddings_loaded is not loaded:
            self._embeddings = {}
            self._embeddings_loaded = loaded
        missing = [
            index for index in chunk_indices if index not in self._embeddings
        ]
        if missing:
            texts = [
                loaded.chunks[index].text[: self.semantic_max_chars]
                for index in missing
            ]
            for index, vector in zip(missing, self._embed(texts)):
                self._embeddings[index] = vector
        query_vector = self._embed([query])[0]
        return [
            float(self._embeddings[index] @ query_vector)
            for index in chunk_indices
        ]

    def _apply_semantic(
        self,
        query: str,
        hits: list[tuple[int, float]],
        reranked: list[tuple[int, float]],
        loaded: LoadedIndex,
    ) -> list[tuple[int, float]]:
        """Add a bounded cosine bonus to the normalised lexical rerank score."""
        if not reranked:
            return reranked
        top_base = hits[0][1] or 1.0
        chunk_indices = [chunk_index for chunk_index, _ in reranked]
        similarities = self._semantic_scores(query, chunk_indices, loaded)
        combined = [
            (
                chunk_index,
                score / top_base
                + self.semantic_weight * similarity
                - rank * 1e-9,
            )
            for rank, ((chunk_index, score), similarity) in enumerate(
                zip(reranked, similarities)
            )
        ]
        combined.sort(key=lambda item: (-item[1], item[0]))
        return combined

    def _rerank_hits(
        self,
        query: str,
        query_tokens: list[str],
        hits: list[tuple[int, float]],
        loaded: LoadedIndex,
    ) -> list[tuple[int, float]]:
        """Re-rank BM25 hits using query-aware path, symbol and code signals.

        BM25 in this index scores ``chunk.text`` and the metadata fields with
        the same weight, so every chunk of a file mentioned in the query gets
        a similar boost. Adding small, bounded bonuses for explicit file,
        module, symbol and identifier mentions promotes the chunk that actually
        contains the answer without overriding the lexical ranking.
        """
        if not hits:
            return []
        query_lower = query.lower()
        raw_tokens = [
            token.lower()
            for token in "".join(
                ch if ch.isalnum() or ch in "._/-" else " "
                for ch in query
            ).split()
            if len(token) >= 3
        ]
        token_set = set(query_tokens) | set(raw_tokens)
        identifiers = list(dict.fromkeys(
            token for token in raw_tokens
            if len(token) >= 4 and _IDENTIFIER_RE.match(token)
        ))
        top_base = hits[0][1] or 1.0
        scored: list[tuple[int, float]] = []

        for rank, (chunk_index, base_score) in enumerate(hits):
            chunk = loaded.chunks[chunk_index]
            file_path = chunk.file_path.lower()
            symbol = (chunk.symbol or "").lower()
            breadcrumb = (chunk.breadcrumb or "").lower()
            basename = file_path.rsplit("/", 1)[-1]
            stem = basename.rsplit(".", 1)[0]
            haystack = " ".join(
                part for part in (file_path, symbol, breadcrumb) if part
            )

            bonus = _METADATA_TOKEN_WEIGHT * sum(
                1 for token in token_set if token in haystack
            )
            if stem and (stem in query_lower or stem in token_set):
                bonus += _METADATA_STEM_WEIGHT
            if basename and basename in query_lower:
                bonus += _METADATA_BASENAME_WEIGHT
            if symbol and (symbol in query_lower or symbol in token_set):
                bonus += _METADATA_SYMBOL_WEIGHT

            if identifiers:
                text_lower = chunk.text.lower()
                bonus += _IDENTIFIER_BODY_WEIGHT * (
                    sum(1 for token in identifiers if token in text_lower)
                    / len(identifiers)
                )

            score = base_score + top_base * bonus
            # Tiny rank-preserving nudge to keep ordering deterministic.
            score -= rank * 1e-9
            scored.append((chunk_index, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def _select_sources(
        self,
        hits: list[tuple[int, float]],
        loaded: LoadedIndex,
        k: int,
    ) -> list[MinimalSource]:
        """Deduplicate, apply per-file cap, and map hits to padded sources."""
        sources: list[MinimalSource] = []
        seen: set[tuple[str, int, int]] = set()
        per_file: dict[str, int] = {}

        def can_take(file_path: str) -> bool:
            if self.max_per_file is None:
                return True
            return per_file.get(file_path, 0) < self.max_per_file

        # First pass: respect per-file cap.
        for chunk_index, _score in hits:
            chunk = loaded.chunks[chunk_index]
            key = (chunk.file_path, chunk.first, chunk.last)
            if key in seen or not can_take(chunk.file_path):
                continue
            seen.add(key)
            per_file[chunk.file_path] = per_file.get(chunk.file_path, 0) + 1
            sources.append(self._padded_source(chunk, loaded))
            if len(sources) >= k:
                return sources

        # Second pass: relax cap if pool was too narrow.
        if len(sources) < k:
            for chunk_index, _score in hits:
                chunk = loaded.chunks[chunk_index]
                key = (chunk.file_path, chunk.first, chunk.last)
                if key in seen:
                    continue
                seen.add(key)
                sources.append(self._padded_source(chunk, loaded))
                if len(sources) >= k:
                    break
        return sources

    def _file_bounds(self, loaded: LoadedIndex) -> dict[str, tuple[int, int]]:
        """Return the character range covered by each file in the index."""
        if self._bounds_loaded is not loaded:
            bounds: dict[str, tuple[int, int]] = {}
            for chunk in loaded.chunks:
                low, high = bounds.get(
                    chunk.file_path, (chunk.first, chunk.last)
                )
                bounds[chunk.file_path] = (
                    min(low, chunk.first),
                    max(high, chunk.last),
                )
            self._bounds_map = bounds
            self._bounds_loaded = loaded
        return self._bounds_map

    def _padded_source(
        self,
        chunk: Chunk,
        loaded: LoadedIndex,
    ) -> MinimalSource:
        """Validate a chunk and widen its span slightly inside the same file."""
        source = self._to_source(chunk)
        if self.context_padding == 0:
            return source

        low, high = self._file_bounds(loaded)[chunk.file_path]
        cap = min(self.max_chunk_size, MAX_CHUNK_SIZE)
        first = max(low, chunk.first - self.context_padding)
        last = min(high, chunk.last + self.context_padding)
        if last - first > cap:
            center = (chunk.first + chunk.last) // 2
            first = max(low, center - cap // 2)
            last = min(high, first + cap)
            if last - first < cap:
                first = max(low, last - cap)
        return MinimalSource(
            file_path=source.file_path,
            first_character_index=first,
            last_character_index=last,
        )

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
