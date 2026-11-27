"""Tests for the fused corpus preparation pipeline."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.indexing import (
    BM25Index,
    Tokenizer,
    chunk_and_tokenize,
    prepare_corpus,
)


def _write_corpus(tmp_path: Path) -> Path:
    """Create a tiny corpus with one file per chunker."""
    (tmp_path / "a.py").write_text(
        "def foo_bar(value):\n    return value + 1\n",
        encoding="utf-8",
    )
    (tmp_path / "b.md").write_text(
        "# Title\n\nSome camelCase and snake_case text.\n",
        encoding="utf-8",
    )
    (tmp_path / "c.txt").write_text(
        "alpha beta alpha\n\ngamma\n",
        encoding="utf-8",
    )
    return tmp_path


def test_prepare_corpus_aligns_chunks_counts_and_fingerprints(
    tmp_path: Path,
) -> None:
    """One pass returns aligned chunks, term counts and file fingerprints."""
    prepared = prepare_corpus(_write_corpus(tmp_path), Tokenizer(), workers=1)

    assert prepared.chunks
    assert len(prepared.term_counts) == len(prepared.chunks)
    assert len(prepared.files) == 3
    assert all(isinstance(counts, dict) for counts in prepared.term_counts)
    assert sum(sum(counts.values()) for counts in prepared.term_counts) > 0


def test_prepare_corpus_parallel_matches_sequential(tmp_path: Path) -> None:
    """Workers must not change chunk order, counts or fingerprints."""
    root = _write_corpus(tmp_path)
    tokenizer = Tokenizer()

    sequential = prepare_corpus(root, tokenizer, workers=1)
    parallel = prepare_corpus(root, tokenizer, workers=2)

    assert [chunk.chunk_id for chunk in sequential.chunks] == [
        chunk.chunk_id for chunk in parallel.chunks
    ]
    assert sequential.term_counts == parallel.term_counts
    assert sequential.files == parallel.files


def test_prepare_corpus_rejects_zero_workers(tmp_path: Path) -> None:
    """An invalid worker count fails with an actionable message."""
    with pytest.raises(ValueError, match="workers"):
        prepare_corpus(_write_corpus(tmp_path), Tokenizer(), workers=0)


def test_chunk_and_tokenize_matches_prepared_counts(tmp_path: Path) -> None:
    """The preview helper and the indexing helper agree on every chunk."""
    root = _write_corpus(tmp_path)
    tokenizer = Tokenizer()

    chunks, docs = chunk_and_tokenize(root, tokenizer, workers=1)
    prepared = prepare_corpus(root, tokenizer, workers=1)

    assert [chunk.chunk_id for chunk in chunks] == [
        chunk.chunk_id for chunk in prepared.chunks
    ]
    assert [Counter(doc) for doc in docs] == [
        Counter(counts) for counts in prepared.term_counts
    ]


def test_build_from_counts_matches_build() -> None:
    """Counting tokens in the workers cannot change the resulting index."""
    docs = [
        ["alpha", "alpha", "beta"],
        ["beta", "gamma"],
        [],
    ]

    from_tokens = BM25Index()
    from_tokens.build(docs)
    from_counts = BM25Index()
    from_counts.build_from_counts(Counter(doc) for doc in docs)

    assert from_counts.to_dict() == from_tokens.to_dict()
