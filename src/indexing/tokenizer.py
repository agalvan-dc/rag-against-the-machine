"""Code-aware tokenizer shared by indexing and querying.

Normalises text with NFKC and lowercase, extracts identifiers and numbers,
splits ``snake_case``, ``camelCase`` and ``kebab-case`` while keeping both the
full token and its parts, removes natural-language stopwords and adds path,
symbol and breadcrumb tokens. Code identifiers such as
``Qwen3ForCausalLM`` or ``trust_remote_code`` must survive as useful terms.

The exact same function must tokenise chunks and queries, otherwise BM25
scores become inconsistent.

Used by: ``src.indexing.lexical`` and ``src.retrieval.retriever``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import ClassVar

from src.chunking import Chunk
from src.utils import normalize_unicode

TOKENIZER_VERSION = 1
"""Version of the tokenisation rules, mixed into the index fingerprint."""

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|\w+", re.UNICODE)
"""Match dotted versions first, then identifiers and plain numbers."""

_IDENTIFIER_SEPARATORS_RE = re.compile(r"[_\-\s]+", re.UNICODE)
_LOWER_UPPER_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_WORD_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")

_STEMMING_SUFFIXES: tuple[str, ...] = (
    "ational",
    "iveness",
    "fulness",
    "ousness",
    "ization",
    "ation",
    "ingly",
    "edly",
    "ness",
    "ment",
    "ing",
    "ed",
    "ly",
    "es",
    "s",
)
"""Suffixes removed by the optional light stemmer, longest first."""

_MIN_STEM_REMAINDER = 3
"""A stem must keep at least this many characters after stripping."""


class Tokenizer:
    """Turn text into searchable terms for both indexing and querying.

    Args:
        stopwords: Extra stopwords added to :data:`DEFAULT_STOPWORDS`. They
            are lowercased before use.
        use_stemming: Enable a conservative suffix stemmer. Disabled by
            default so code identifiers stay untouched.
        min_stem_length: Minimum token length required before stemming is
            attempted. Must be at least ``1``.

    Raises:
        ValueError: If ``min_stem_length`` is smaller than ``1``.

    Attributes:
        stopwords: Combined, lower-case stopword set.
        use_stemming: Whether the light stemmer is enabled.
        min_stem_length: Minimum token length for stemming.
    """

    DEFAULT_STOPWORDS: ClassVar[frozenset[str]] = frozenset({
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "nor",
        "of",
        "off",
        "on",
        "once",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    })
    """Natural-language function words removed from search terms."""

    def __init__(
        self,
        *,
        stopwords: Iterable[str] | None = None,
        use_stemming: bool = False,
        min_stem_length: int = 6,
    ) -> None:
        """Initialise the tokenizer configuration."""
        if min_stem_length < 1:
            raise ValueError("min_stem_length must be at least 1.")

        extra = {
            word.strip().lower()
            for word in (stopwords or ())
            if word.strip()
        }
        self.stopwords = self.DEFAULT_STOPWORDS | frozenset(extra)
        self.use_stemming = use_stemming
        self.min_stem_length = min_stem_length

    def config(self) -> dict[str, object]:
        """Return the JSON-friendly settings that affect tokenisation.

        The digest is mixed into the index fingerprint: changing the rules,
        the stopword set or the stemming options invalidates cached results
        that were produced with a different tokenizer. The stopword list is
        summarised by a digest so the manifest stays small.

        Returns:
            A deterministic mapping of version, stopword digest and options.
        """
        stopwords = "\n".join(sorted(self.stopwords)).encode("utf-8")
        return {
            "version": TOKENIZER_VERSION,
            "stopwords_sha256": hashlib.sha256(stopwords).hexdigest(),
            "use_stemming": self.use_stemming,
            "min_stem_length": self.min_stem_length,
        }

    def tokenize(self, text: str) -> list[str]:
        """Convert text into an ordered list of searchable terms.

        The full token and its meaningful parts are both kept, and repeated
        terms stay repeated so BM25 can compute term frequencies.

        Args:
            text: Raw text, identifier, path or chunk body.

        Returns:
            Tokens in first-seen order, including duplicates. Empty or
            whitespace-only input returns an empty list.
        """
        if not text:
            return []

        normalized = normalize_unicode(text)
        tokens: list[str] = []
        for match in _TOKEN_RE.finditer(normalized):
            raw = match.group(0)
            token = raw.lower()
            if token in self.stopwords or not token.strip("_"):
                continue

            token = self._apply_stemming(token)
            tokens.append(token)

            parts = dict.fromkeys(self.split_identifier(raw))
            for part in parts:
                if len(part) < 2 or part in self.stopwords:
                    continue
                stemmed = self._apply_stemming(part)
                if stemmed == token:
                    continue
                tokens.append(stemmed)
        return tokens

    def tokenize_query(self, text: str) -> list[str]:
        """Tokenise a query, deduplicating while preserving order.

        Args:
            text: Raw user question.

        Returns:
            Unique tokens in first-seen order. Empty or stopword-only input
            returns an empty list.
        """
        return list(dict.fromkeys(self.tokenize(text)))

    def tokenize_chunk(self, chunk: Chunk) -> list[str]:
        """Tokenise a chunk body plus its path, symbol and breadcrumb.

        Args:
            chunk: Chunk to tokenise. Only ``search_text`` is read, so the
                stored span and original text are never modified.

        Returns:
            Tokens covering the body and the scoring-only metadata.
        """
        return self.tokenize(chunk.search_text)

    @staticmethod
    def split_identifier(token: str) -> list[str]:
        """Split an identifier into its lower-case parts.

        Handles ``snake_case``, ``kebab-case``, ``camelCase`` and acronym
        sequences such as ``Qwen3ForCausalLM``. Stopwords are not filtered
        here; :meth:`tokenize` decides what is searchable.

        Args:
            token: Identifier or path fragment.

        Returns:
            Lower-case parts in source order, with leading separators ignored.
        """
        normalized = normalize_unicode(token)
        parts: list[str] = []
        for fragment in _IDENTIFIER_SEPARATORS_RE.split(normalized):
            if not fragment:
                continue
            spaced = _LOWER_UPPER_RE.sub(r"\1 \2", fragment)
            spaced = _ACRONYM_WORD_RE.sub(r"\1 \2", spaced)
            parts.extend(
                piece.lower()
                for piece in spaced.split()
                if piece
            )
        return parts

    def _apply_stemming(self, token: str) -> str:
        """Strip one known suffix when stemming is enabled and safe."""
        if (
            not self.use_stemming
            or len(token) < self.min_stem_length
            or not token.isalpha()
        ):
            return token
        for suffix in _STEMMING_SUFFIXES:
            if not token.endswith(suffix):
                continue
            remainder = token[: -len(suffix)]
            if len(remainder) >= _MIN_STEM_REMAINDER:
                return remainder
        return token
