"""Tests for BM25 index construction and scoring.

The corpus is deliberately tiny so every posting, document frequency, IDF and
score can be checked against a hand-computed reference. Values below were
calculated independently with the standard BM25 formula:

``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``
``score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))``
"""

from __future__ import annotations

import json
import math

import pytest

from src.chunking import Chunk
from src.indexing import BM25Index, Tokenizer

DOCS: list[list[str]] = [
    ["adapter", "adapter", "model"],
    ["model", "tensor"],
    ["adapter", "tensor", "fp8"],
]
"""Three chunks: two repeated terms, two shared terms and one unique term."""

IDF_ADAPTER = 0.47000362924573563
IDF_FP8 = 0.9808292530117263


def build_reference() -> BM25Index:
    """Build the shared toy index with the default parameters."""
    index = BM25Index()
    index.build(DOCS)
    return index


def reference_payload() -> dict[str, object]:
    """Return a fresh serialised copy of the toy index."""
    return build_reference().to_dict()


def test_build_document_lengths_and_average() -> None:
    """Document lengths count tokens, including duplicates."""
    index = build_reference()

    assert index.doc_lengths == [3, 2, 3]
    assert index.n_chunks == 3
    assert len(index) == 3
    assert index.avgdl == pytest.approx(8 / 3)


def test_build_postings_store_chunk_index_and_term_frequency() -> None:
    """Every posting is a ``(chunk_index, tf)`` pair in index order."""
    index = build_reference()

    assert index.postings == {
        "adapter": [(0, 2), (2, 1)],
        "model": [(0, 1), (1, 1)],
        "tensor": [(1, 1), (2, 1)],
        "fp8": [(2, 1)],
    }


def test_df_counts_documents_not_occurrences() -> None:
    """``adapter`` appears three times but only in two chunks."""
    index = build_reference()

    assert index.df == {
        "adapter": 2,
        "model": 2,
        "tensor": 2,
        "fp8": 1,
    }


def test_idf_matches_the_reference_formula() -> None:
    """Precomputed IDF equals the manual value for shared and unique terms."""
    index = build_reference()

    assert index.idf("adapter") == pytest.approx(IDF_ADAPTER)
    assert index.idf("model") == pytest.approx(IDF_ADAPTER)
    assert index.idf("tensor") == pytest.approx(IDF_ADAPTER)
    assert index.idf("fp8") == pytest.approx(IDF_FP8)
    assert index.idf_scores["adapter"] == pytest.approx(IDF_ADAPTER)


def test_idf_of_unknown_term_is_zero() -> None:
    """A term absent from the corpus has no inverse document frequency."""
    index = build_reference()

    assert index.idf("missing") == 0.0


@pytest.mark.parametrize(
    ("query", "chunk_index", "expected"),
    [
        (["adapter"], 0, 0.6454985466035854),
        (["adapter"], 1, 0.0),
        (["adapter"], 2, 0.4449738501734775),
        (["model"], 0, 0.4449738501734775),
        (["model"], 1, 0.5295815540797021),
        (["adapter", "tensor"], 2, 0.889947700346955),
        (["fp8"], 2, 0.9285957424963089),
        (["missing"], 0, 0.0),
    ],
)
def test_score_matches_hand_computed_reference(
    query: list[str],
    chunk_index: int,
    expected: float,
) -> None:
    """Each score equals the BM25 value calculated outside the class."""
    index = build_reference()

    assert index.score(query, chunk_index) == pytest.approx(expected)


def test_score_out_of_range_raises_index_error() -> None:
    """Scoring a non-existent chunk is a programming error, not zero."""
    index = build_reference()

    with pytest.raises(IndexError):
        index.score(["adapter"], 3)
    with pytest.raises(IndexError):
        index.score(["adapter"], -1)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            ["adapter"],
            [(0, 0.6454985466035854), (2, 0.4449738501734775)],
        ),
        (
            ["model"],
            [(1, 0.5295815540797021), (0, 0.4449738501734775)],
        ),
        (
            ["adapter", "tensor"],
            [
                (2, 0.889947700346955),
                (0, 0.6454985466035854),
                (1, 0.5295815540797021),
            ],
        ),
        (["fp8"], [(2, 0.9285957424963089)]),
        (["missing"], []),
    ],
)
def test_search_ranks_by_descending_score(
    query: list[str],
    expected: list[tuple[int, float]],
) -> None:
    """Ranking is score-descending and excludes documents scoring zero."""
    index = build_reference()
    results = index.search(query, k=10)

    assert [chunk for chunk, _ in results] == [chunk for chunk, _ in expected]
    assert [score for _, score in results] == pytest.approx(
        [score for _, score in expected]
    )


def test_search_breaks_ties_by_ascending_chunk_index() -> None:
    """Identical scores are ordered by chunk index for reproducibility."""
    index = BM25Index()
    index.build([["term"], ["term"], ["term"]])

    results = index.search(["term"], k=3)

    assert [chunk for chunk, _ in results] == [0, 1, 2]
    assert results[0][1] == pytest.approx(results[1][1])
    assert results[1][1] == pytest.approx(results[2][1])


def test_search_respects_k() -> None:
    """Only the first ``k`` ranked chunks are returned."""
    index = build_reference()

    assert len(index.search(["adapter", "tensor"], k=1)) == 1
    assert len(index.search(["adapter", "tensor"], k=2)) == 2


@pytest.mark.parametrize("k", [0, -1, -10])
def test_search_non_positive_k_returns_empty(k: int) -> None:
    """``k <= 0`` is a valid request for no results."""
    index = build_reference()

    assert index.search(["adapter"], k=k) == []


def test_search_empty_query_returns_empty() -> None:
    """An empty query has no terms to score."""
    index = build_reference()

    assert index.search([], k=5) == []


def test_search_on_empty_index_returns_empty() -> None:
    """An index without chunks never divides by ``avgdl``."""
    index = BM25Index()

    assert len(index) == 0
    assert index.avgdl == 0.0
    assert index.search(["adapter"], k=5) == []
    with pytest.raises(IndexError):
        index.score(["adapter"], 0)


def test_empty_documents_are_supported() -> None:
    """Empty chunks are valid and leave ``avgdl`` at zero."""
    index = BM25Index()
    index.build([[], []])

    assert index.n_chunks == 2
    assert index.doc_lengths == [0, 0]
    assert index.avgdl == 0.0
    assert index.postings == {}
    assert index.search(["anything"], k=2) == []


def test_repeated_query_terms_do_not_change_the_score() -> None:
    """A query term contributes once, no matter how often it is repeated."""
    index = build_reference()

    once = index.score(["adapter"], 0)
    repeated = index.score(["adapter", "adapter", "adapter"], 0)

    assert repeated == pytest.approx(once)
    assert index.search(["adapter", "adapter"], k=1) == index.search(
        ["adapter"], k=1
    )


def test_build_is_deterministic() -> None:
    """Two independent builds serialise to exactly the same state."""
    first = build_reference()
    second = build_reference()

    assert first.to_dict() == second.to_dict()


def test_rebuild_replaces_previous_state() -> None:
    """Calling ``build`` again must not leak old postings or lengths."""
    index = build_reference()
    index.build([["other"]])

    assert index.n_chunks == 1
    assert index.doc_lengths == [1]
    assert index.postings == {"other": [(0, 1)]}
    assert index.df == {"other": 1}
    assert index.idf("adapter") == 0.0


def test_rebuild_clears_cached_scoring_arrays() -> None:
    """A search before ``build`` must not leave stale NumPy views behind."""
    index = build_reference()
    assert index.search(["adapter"], k=1)

    index.build([["other"]])

    assert index.search(["adapter"], k=1) == []
    assert index.search(["other"], k=1)[0][0] == 0


def test_custom_k1_and_b_change_the_scores() -> None:
    """The stored parameters are used by both scoring and search."""
    index = BM25Index(k1=1.2, b=0.5)
    index.build(DOCS)

    assert index.k1 == pytest.approx(1.2)
    assert index.b == pytest.approx(0.5)
    assert index.score(["adapter"], 0) == pytest.approx(0.6314552576125915)
    assert index.score(["adapter"], 2) == pytest.approx(0.4545090041057664)
    assert index.score(["fp8"], 2) == pytest.approx(0.9484942226926585)


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (0.0, 0.75),
        (-1.0, 0.75),
        (1.5, -0.1),
        (1.5, 1.1),
        (math.nan, 0.75),
        (1.5, math.inf),
    ],
)
def test_constructor_rejects_invalid_parameters(k1: float, b: float) -> None:
    """Saturation and length normalisation must be finite and in range."""
    with pytest.raises(ValueError):
        BM25Index(k1=k1, b=b)


def test_to_dict_is_json_serialisable() -> None:
    """The serialised state only contains JSON-friendly values."""
    payload = build_reference().to_dict()

    encoded = json.dumps(payload)
    decoded = json.loads(encoded)

    assert decoded["k1"] == pytest.approx(1.5)
    assert decoded["b"] == pytest.approx(0.75)
    assert decoded["postings"]["adapter"] == [[0, 2], [2, 1]]


def test_to_dict_from_dict_round_trip() -> None:
    """Serialising and restoring preserves every observable attribute."""
    original = build_reference()

    restored = BM25Index.from_dict(original.to_dict())

    assert restored.to_dict() == original.to_dict()
    assert restored.doc_lengths == original.doc_lengths
    assert restored.postings == original.postings
    assert restored.df == original.df
    assert restored.idf_scores == pytest.approx(original.idf_scores)
    assert restored.n_chunks == original.n_chunks
    assert restored.avgdl == pytest.approx(original.avgdl)
    assert restored.search(["adapter", "tensor"], k=3) == original.search(
        ["adapter", "tensor"], k=3
    )


def test_from_dict_accepts_json_round_trip() -> None:
    """The persisted state can travel through ``json.dumps``/``loads``."""
    original = build_reference()
    payload = json.loads(json.dumps(original.to_dict()))

    restored = BM25Index.from_dict(payload)

    assert restored.to_dict() == original.to_dict()


def test_from_dict_recomputes_derived_fields_when_missing() -> None:
    """``df``, ``idf_scores``, ``n_chunks`` and ``avgdl`` are derivable."""
    original = build_reference()
    payload = original.to_dict()
    for field in ("df", "idf_scores", "n_chunks", "avgdl"):
        del payload[field]

    restored = BM25Index.from_dict(payload)

    assert restored.df == original.df
    assert restored.idf_scores == pytest.approx(original.idf_scores)
    assert restored.n_chunks == original.n_chunks
    assert restored.avgdl == pytest.approx(original.avgdl)


@pytest.mark.parametrize("field", ["k1", "b", "doc_lengths", "postings"])
def test_from_dict_requires_core_fields(field: str) -> None:
    """A payload missing a core field fails with an actionable error."""
    payload = reference_payload()
    del payload[field]

    with pytest.raises(ValueError, match=field):
        BM25Index.from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("k1", 0),
        ("k1", -1.5),
        ("b", -0.1),
        ("b", 1.1),
        ("n_chunks", 99),
        ("doc_lengths", [3, -1, 3]),
        ("doc_lengths", [3, "2", 3]),
        ("postings", {"adapter": [[99, 1]]}),
        ("postings", {"adapter": [[0, 0]]}),
        ("postings", {"adapter": [[0, 1], [0, 2]]}),
        ("postings", {"adapter": [[0]]}),
        ("postings", {"": [[0, 1]]}),
    ],
)
def test_from_dict_rejects_invalid_values(field: str, value: object) -> None:
    """Malformed persisted state raises ``ValueError`` instead of crashing."""
    payload = reference_payload()
    payload[field] = value

    with pytest.raises(ValueError):
        BM25Index.from_dict(payload)


def test_from_dict_rejects_non_mapping() -> None:
    """The public constructor only accepts a mapping payload."""
    with pytest.raises(ValueError):
        BM25Index.from_dict([])  # type: ignore[arg-type]


def test_from_chunks_uses_the_tokenizer_and_search_text() -> None:
    """Chunks are tokenised through ``tokenize_chunk``, metadata included."""
    chunks = [
        Chunk.from_span(
            "adapter adapter model",
            file_path="docs/adapters.md",
            first=0,
            last=21,
        ),
        Chunk.from_span(
            "model tensor",
            file_path="code/runtime.py",
            first=0,
            last=12,
            symbol="run_model",
        ),
    ]
    tokenizer = Tokenizer()

    index = BM25Index.from_chunks(chunks, tokenizer)

    assert len(index) == 2
    assert index.n_chunks == 2
    assert index.idf("run_model") > 0.0
    assert index.idf("adapters") > 0.0
    results = index.search(tokenizer.tokenize_query("adapter"), k=1)
    assert results
    assert results[0][0] == 0
    assert results[0][1] > 0.0


def test_from_chunks_on_empty_input_returns_empty_index() -> None:
    """No chunks is a valid corpus and yields a usable empty index."""
    index = BM25Index.from_chunks([], Tokenizer())

    assert len(index) == 0
    assert index.avgdl == 0.0
    assert index.search(["adapter"], k=5) == []
