"""Lexical retrieval: BM25 index construction and scoring.

Implements BM25 over an inverted index: per-chunk term frequencies, document
lengths, document frequencies, average document length and precomputed IDF.
The postings are built in pure Python and serialised as JSON; query scoring is
vectorised with NumPy, so a search touches only the posting lists of the query
terms and accumulates their scores in one array instead of one Python
dictionary update per posting.

No external BM25 library is used, which keeps tokenisation, field weights,
persistence and incremental updates under our control.

Used by: ``src.indexing.indexer`` (build) and ``src.retrieval.retriever``
(query).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from src.chunking import Chunk

from .tokenizer import Tokenizer


def _inverse_document_frequency(df: int, n_chunks: int) -> float:
    """Return the BM25 IDF for a term seen in ``df`` of ``n_chunks``.

    Args:
        df: Number of chunks containing the term.
        n_chunks: Total number of chunks in the corpus.

    Returns:
        ``ln(1 + (N - df + 0.5) / (df + 0.5))``, or ``0.0`` for a term that
        does not occur in the corpus.
    """
    if df <= 0 or n_chunks <= 0:
        return 0.0
    return math.log(1.0 + (n_chunks - df + 0.5) / (df + 0.5))


def _as_mapping(value: object, field: str) -> Mapping[object, object]:
    """Validate that ``value`` is a mapping and return it."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping.")
    return value


def _as_sequence(value: object, field: str) -> Sequence[object]:
    """Validate that ``value`` is a non-string sequence and return it."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, Sequence
    ):
        raise ValueError(f"{field} must be a sequence.")
    return value


def _as_int(value: object, field: str) -> int:
    """Validate that ``value`` is an integer, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer.")
    return value


def _as_float(value: object, field: str) -> float:
    """Validate that ``value`` is a real number, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number.")
    return float(value)


def _parse_postings(
    raw_postings: object,
    n_chunks: int,
) -> dict[str, list[tuple[int, int]]]:
    """Validate and normalise the serialised posting lists.

    Args:
        raw_postings: Mapping of term to ``[chunk_index, term_frequency]``
            pairs, as produced by :meth:`BM25Index.to_dict`.
        n_chunks: Number of chunks used to validate every index.

    Returns:
        Posting lists sorted by chunk index.

    Raises:
        ValueError: If a term, index or frequency is invalid, if a chunk is
            listed twice for the same term, or if the payload is not a
            mapping.
    """
    mapping = _as_mapping(raw_postings, "postings")
    postings: dict[str, list[tuple[int, int]]] = {}
    for term, raw_entries in mapping.items():
        if not isinstance(term, str) or not term:
            raise ValueError("postings keys must be non-empty strings.")
        entries = _as_sequence(raw_entries, f"postings[{term!r}]")
        parsed: list[tuple[int, int]] = []
        seen: set[int] = set()
        for entry in entries:
            pair = _as_sequence(entry, f"postings[{term!r}][]")
            if len(pair) != 2:
                raise ValueError(
                    f"postings[{term!r}] entries must have two values."
                )
            chunk_index = _as_int(pair[0], f"postings[{term!r}] index")
            frequency = _as_int(pair[1], f"postings[{term!r}] frequency")
            if not 0 <= chunk_index < n_chunks:
                raise ValueError(
                    f"postings[{term!r}] index {chunk_index} is out of "
                    f"range for {n_chunks} chunks."
                )
            if frequency < 1:
                raise ValueError(
                    f"postings[{term!r}] frequency must be positive."
                )
            if chunk_index in seen:
                raise ValueError(
                    f"postings[{term!r}] lists chunk {chunk_index} twice."
                )
            seen.add(chunk_index)
            parsed.append((chunk_index, frequency))
        parsed.sort()
        postings[term] = parsed
    return postings


class BM25Index:
    """An inverted index that scores chunks with the BM25 ranking function.

    The index stores, for every term, the chunks where it occurs and its term
    frequency. Global statistics (document lengths, document frequencies and
    average length) are computed once at build time, together with the IDF of
    every term, so queries only accumulate scores.

    Args:
        k1: Term-frequency saturation parameter. Must be finite and positive.
        b: Length-normalisation parameter between ``0`` and ``1``.

    Raises:
        ValueError: If ``k1`` or ``b`` is outside its valid range.

    Attributes:
        k1: Term-frequency saturation parameter.
        b: Length-normalisation parameter.
        postings: Term to ``(chunk_index, term_frequency)`` pairs.
        doc_lengths: Number of tokens in each chunk, duplicates included.
        df: Number of chunks containing each term.
        idf_scores: Precomputed IDF for every term in the corpus.
        n_chunks: Number of indexed chunks.
        avgdl: Mean chunk length in tokens.
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        """Validate the ranking parameters and start with an empty index."""
        if not math.isfinite(k1) or k1 <= 0.0:
            raise ValueError("k1 must be finite and greater than 0.")
        if not math.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must be finite and between 0 and 1.")

        self.k1 = float(k1)
        self.b = float(b)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_lengths: list[int] = []
        self.df: dict[str, int] = {}
        self.idf_scores: dict[str, float] = {}
        self.n_chunks = 0
        self.avgdl = 0.0
        self._posting_arrays: dict[
            str,
            tuple[NDArray[np.int64], NDArray[np.float64]],
        ] = {}
        self._lengths: NDArray[np.float64] | None = None

    def build(self, tokenized_docs: Iterable[Sequence[str]]) -> None:
        """Replace the current index with one built from tokenised chunks.

        The build is atomic: the existing state is only replaced once every
        document has been counted, so a failure leaves the previous index
        intact.

        Args:
            tokenized_docs: One sequence of tokens per chunk. Duplicates are
                meaningful because they encode the term frequency.
        """
        self.build_from_counts(Counter(tokens) for tokens in tokenized_docs)

    def build_from_counts(
        self,
        term_counts: Iterable[Mapping[str, int]],
    ) -> None:
        """Replace the index using precomputed per-chunk term frequencies.

        This is the hot path of indexing: the tokenizer has already counted
        each chunk, so the build loop only has to append postings.

        Args:
            term_counts: One mapping of term to frequency per chunk. Frequencies
                must be non-negative integers.
        """
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_lengths: list[int] = []

        for chunk_index, frequencies in enumerate(term_counts):
            doc_lengths.append(sum(frequencies.values()))
            for term, frequency in frequencies.items():
                postings[term].append((chunk_index, frequency))

        n_chunks = len(doc_lengths)
        avgdl = sum(doc_lengths) / n_chunks if n_chunks else 0.0
        # A term appears at most once per posting list, so its length is its
        # document frequency. Deriving it here avoids one dictionary update per
        # (chunk, term) pair during the hot build loop.
        document_frequencies = {
            term: len(entries) for term, entries in postings.items()
        }
        idf_scores = {
            term: _inverse_document_frequency(df, n_chunks)
            for term, df in document_frequencies.items()
        }

        self.postings = dict(postings)
        self.doc_lengths = doc_lengths
        self.df = document_frequencies
        self.idf_scores = idf_scores
        self.n_chunks = n_chunks
        self.avgdl = avgdl
        self._clear_arrays()

    @classmethod
    def from_chunks(
        cls,
        chunks: Iterable[Chunk],
        tokenizer: Tokenizer,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        """Build an index by tokenising chunks with the shared tokenizer.

        Args:
            chunks: Chunks in their final retrieval order.
            tokenizer: Tokenizer used for both indexing and querying.
            k1: Term-frequency saturation parameter.
            b: Length-normalisation parameter.

        Returns:
            A populated :class:`BM25Index`, empty when ``chunks`` is empty.
        """
        index = cls(k1=k1, b=b)
        index.build(tokenizer.tokenize_chunk(chunk) for chunk in chunks)
        return index

    def idf(self, term: str) -> float:
        """Return the precomputed IDF of ``term``, or ``0.0`` if absent."""
        return self.idf_scores.get(term, 0.0)

    def score(self, query_tokens: Iterable[str], chunk_index: int) -> float:
        """Score one chunk against a query.

        Repeated query terms contribute once, mirroring :meth:`search`.

        Args:
            query_tokens: Tokenised query.
            chunk_index: Zero-based position of the chunk to score.

        Returns:
            The BM25 score, or ``0.0`` when the chunk shares no query term.

        Raises:
            IndexError: If ``chunk_index`` is outside ``0..n_chunks-1``.
        """
        if not 0 <= chunk_index < self.n_chunks:
            raise IndexError(
                f"chunk_index {chunk_index} is out of range for "
                f"{self.n_chunks} chunks."
            )
        if self.avgdl <= 0.0:
            return 0.0

        total = 0.0
        for term in dict.fromkeys(query_tokens):
            total += self._term_score(term, chunk_index)
        return total

    def search(
        self,
        query_tokens: Iterable[str],
        k: int,
    ) -> list[tuple[int, float]]:
        """Return the ``k`` best chunks for a tokenised query.

        Scoring is vectorised with NumPy: each query term contributes one
        array operation over its posting list, and the final ranking uses a
        stable lexicographic sort so ties keep ascending chunk order.

        Args:
            query_tokens: Tokenised query. Duplicates are ignored.
            k: Maximum number of results. Non-positive values return ``[]``.

        Returns:
            ``(chunk_index, score)`` pairs sorted by descending score and,
            on ties, by ascending chunk index. Chunks scoring zero are not
            returned.
        """
        if k <= 0 or self.n_chunks == 0 or self.avgdl <= 0.0:
            return []

        terms = [
            term
            for term in dict.fromkeys(query_tokens)
            if self.idf_scores.get(term, 0.0) != 0.0
        ]
        if not terms:
            return []

        lengths = self._length_array()
        norm = self.k1 * (1.0 - self.b + self.b * lengths / self.avgdl)
        scores = np.zeros(self.n_chunks, dtype=np.float64)
        for term in terms:
            indices, frequencies = self._posting_arrays_for(term)
            if indices.size == 0:
                continue
            denominator = frequencies + norm[indices]
            scores[indices] += (
                self.idf_scores[term]
                * frequencies
                * (self.k1 + 1.0)
                / denominator
            )

        candidates = np.flatnonzero(scores > 0.0)
        if candidates.size == 0:
            return []
        order = np.lexsort((candidates, -scores[candidates]))
        top = candidates[order[:k]]
        return [(int(index), float(scores[index])) for index in top]

    def to_dict(self) -> dict[str, object]:
        """Serialise the index into JSON-friendly values.

        Returns:
            A new dictionary with parameters, statistics and postings. Dictionary
            keys are sorted so repeated builds serialise identically.
        """
        return {
            "k1": self.k1,
            "b": self.b,
            "n_chunks": self.n_chunks,
            "avgdl": self.avgdl,
            "doc_lengths": list(self.doc_lengths),
            "df": dict(sorted(self.df.items())),
            "idf_scores": dict(sorted(self.idf_scores.items())),
            "postings": {
                term: [[chunk, freq] for chunk, freq in entries]
                for term, entries in sorted(self.postings.items())
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> BM25Index:
        """Restore an index from :meth:`to_dict` output.

        ``df``, ``idf_scores``, ``n_chunks`` and ``avgdl`` are recomputed from
        the posting lists, so a stale copy of those fields cannot corrupt the
        restored index.

        Args:
            payload: Mapping produced by :meth:`to_dict`, possibly after a
                JSON round-trip.

        Returns:
            A validated :class:`BM25Index` with the stored ``k1`` and ``b``.

        Raises:
            ValueError: If a required field is missing, a value has the wrong
                type, or a posting is inconsistent with the chunk count.
        """
        if not isinstance(payload, Mapping):
            raise ValueError("BM25 payload must be a mapping.")

        required = ("k1", "b", "doc_lengths", "postings")
        for field in required:
            if field not in payload:
                raise ValueError(f"BM25 payload is missing {field!r}.")

        k1 = _as_float(payload["k1"], "k1")
        b = _as_float(payload["b"], "b")
        raw_lengths = _as_sequence(payload["doc_lengths"], "doc_lengths")
        doc_lengths = [
            _as_int(value, "doc_lengths[]") for value in raw_lengths
        ]
        if any(length < 0 for length in doc_lengths):
            raise ValueError("doc_lengths must be non-negative.")

        n_chunks = len(doc_lengths)
        if "n_chunks" in payload:
            stored_n_chunks = _as_int(payload["n_chunks"], "n_chunks")
            if stored_n_chunks != n_chunks:
                raise ValueError(
                    "n_chunks does not match the number of doc_lengths."
                )

        postings = _parse_postings(payload["postings"], n_chunks)
        document_frequencies = {
            term: len(entries) for term, entries in postings.items()
        }

        index = cls(k1=k1, b=b)
        index.postings = postings
        index.doc_lengths = doc_lengths
        index.df = document_frequencies
        index.idf_scores = {
            term: _inverse_document_frequency(df, n_chunks)
            for term, df in document_frequencies.items()
        }
        index.n_chunks = n_chunks
        index.avgdl = sum(doc_lengths) / n_chunks if n_chunks else 0.0
        index._clear_arrays()
        return index

    def __len__(self) -> int:
        """Return the number of indexed chunks."""
        return self.n_chunks

    def _clear_arrays(self) -> None:
        """Drop the NumPy views so the next search rebuilds them."""
        self._posting_arrays.clear()
        self._lengths = None

    def _length_array(self) -> NDArray[np.float64]:
        """Return the cached document lengths as a float64 array."""
        if self._lengths is None:
            self._lengths = np.asarray(self.doc_lengths, dtype=np.float64)
        return self._lengths

    def _posting_arrays_for(
        self,
        term: str,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Return cached index/frequency arrays for one term's postings."""
        cached = self._posting_arrays.get(term)
        if cached is not None:
            return cached
        entries = self.postings.get(term)
        if not entries:
            result: tuple[NDArray[np.int64], NDArray[np.float64]] = (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )
        else:
            pairs = np.asarray(entries, dtype=np.int64)
            result = (
                pairs[:, 0],
                pairs[:, 1].astype(np.float64),
            )
        self._posting_arrays[term] = result
        return result

    def _term_score(self, term: str, chunk_index: int) -> float:
        """Score one term in one chunk, looking up its posting."""
        idf = self.idf_scores.get(term, 0.0)
        if idf == 0.0:
            return 0.0
        for index, frequency in self.postings.get(term, ()):
            if index == chunk_index:
                return self._score_term(
                    idf,
                    frequency,
                    self.doc_lengths[chunk_index],
                )
        return 0.0

    def _score_term(
        self,
        idf: float,
        frequency: int,
        doc_length: int,
    ) -> float:
        """Apply the BM25 term formula with the stored parameters."""
        denominator = frequency + self.k1 * (
            1.0 - self.b + self.b * doc_length / self.avgdl
        )
        return idf * frequency * (self.k1 + 1.0) / denominator
