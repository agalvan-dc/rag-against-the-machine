"""End-to-end tests for the indexing orchestration."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexing.indexer import Indexer, IndexResult
from src.indexing.store import IndexStore
from src.indexing.tokenizer import Tokenizer


def _write_corpus(root: Path) -> None:
    """Create a tiny corpus with the three supported chunkers."""
    (root / "a.py").write_text(
        "def alpha():\n    return 'alpha'\n",
        encoding="utf-8",
    )
    (root / "b.md").write_text(
        "# Beta\n\nbeta beta\n",
        encoding="utf-8",
    )
    (root / "c.txt").write_text(
        "gamma gamma gamma\n",
        encoding="utf-8",
    )


def _index(
    corpus: Path,
    index_dir: Path,
    *,
    workers: int | None = 1,
) -> IndexResult:
    """Build one index with progress disabled for clean test output."""
    return Indexer(
        corpus,
        index_dir,
        max_chunk_size=2000,
        workers=workers,
    ).index(progress=False)


def test_indexer_writes_a_loadable_generation(tmp_path: Path) -> None:
    """A tiny corpus produces the three artifacts and a valid manifest."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)
    index_dir = tmp_path / "index"

    result = _index(corpus, index_dir)

    loaded = IndexStore(index_dir).load()
    assert (index_dir / "chunks.jsonl").is_file()
    assert (index_dir / "bm25.json.gz").is_file()
    assert (index_dir / "manifest.json").is_file()
    assert result.n_files == 3
    assert result.n_chunks == len(loaded.chunks)
    assert loaded.manifest.n_chunks == result.n_chunks
    assert loaded.manifest.n_files == result.n_files
    assert loaded.manifest.fingerprint == result.fingerprint
    assert result.n_terms == len(loaded.bm25.postings)
    assert result.n_tokens == sum(loaded.bm25.doc_lengths)
    assert result.elapsed_seconds >= 0.0


def test_indexer_keeps_exact_spans_and_bounds(tmp_path: Path) -> None:
    """Every stored chunk keeps its exact half-open span and size limit."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)
    index_dir = tmp_path / "index"

    _index(corpus, index_dir)
    loaded = IndexStore(index_dir).load()

    assert loaded.chunks
    assert all(chunk.length <= 2000 for chunk in loaded.chunks)
    assert all(chunk.first < chunk.last for chunk in loaded.chunks)
    assert all(len(chunk.text) == chunk.length for chunk in loaded.chunks)
    assert {Path(chunk.file_path).name for chunk in loaded.chunks} == {
        "a.py",
        "b.md",
        "c.txt",
    }


def test_indexer_is_deterministic(tmp_path: Path) -> None:
    """The same corpus and configuration produce the same fingerprint."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)

    first = _index(corpus, tmp_path / "first")
    second = _index(corpus, tmp_path / "second")

    assert first.fingerprint == second.fingerprint
    assert first.n_chunks == second.n_chunks
    assert first.n_files == second.n_files


def test_indexer_parallel_matches_sequential(tmp_path: Path) -> None:
    """Workers do not change chunk order, identifiers or fingerprint."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)

    sequential = _index(corpus, tmp_path / "sequential", workers=1)
    parallel = _index(corpus, tmp_path / "parallel", workers=2)

    sequential_chunks = IndexStore(tmp_path / "sequential").load().chunks
    parallel_chunks = IndexStore(tmp_path / "parallel").load().chunks

    assert sequential.fingerprint == parallel.fingerprint
    assert [chunk.chunk_id for chunk in sequential_chunks] == [
        chunk.chunk_id for chunk in parallel_chunks
    ]


def test_indexer_ranks_the_expected_chunk(tmp_path: Path) -> None:
    """The persisted BM25 index ranks the chunk that contains the query."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)
    index_dir = tmp_path / "index"

    _index(corpus, index_dir)
    loaded = IndexStore(index_dir).load()
    tokenizer = Tokenizer()

    results = loaded.bm25.search(tokenizer.tokenize_query("alpha"), 3)

    assert results
    assert "alpha" in loaded.chunks[results[0][0]].text


def test_indexer_rejects_invalid_chunk_size(tmp_path: Path) -> None:
    """An invalid size fails before touching the corpus."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        Indexer(
            tmp_path / "corpus",
            tmp_path / "index",
            max_chunk_size=0,
        )


def test_indexer_rejects_invalid_workers(tmp_path: Path) -> None:
    """Zero workers is rejected explicitly."""
    with pytest.raises(ValueError, match="workers"):
        Indexer(
            tmp_path / "corpus",
            tmp_path / "index",
            workers=0,
        )


def test_indexer_rejects_invalid_bm25_parameters(tmp_path: Path) -> None:
    """BM25 parameters are validated before the corpus is read."""
    with pytest.raises(ValueError, match="k1"):
        Indexer(tmp_path / "corpus", tmp_path / "index", k1=0.0)

    with pytest.raises(ValueError, match="b"):
        Indexer(tmp_path / "corpus", tmp_path / "index", b=2.0)


def test_indexer_rejects_a_missing_corpus(tmp_path: Path) -> None:
    """A missing corpus produces an actionable ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _index(tmp_path / "missing", tmp_path / "index")


def test_indexer_rejects_an_empty_directory(tmp_path: Path) -> None:
    """A directory without indexable files is not silently indexed."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    with pytest.raises(ValueError, match="No indexable files"):
        _index(corpus, tmp_path / "index")


def test_indexer_accepts_a_single_file(tmp_path: Path) -> None:
    """A single file is a valid corpus and keeps its logical path."""
    target = tmp_path / "sample.py"
    target.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    index_dir = tmp_path / "index"

    result = _index(target, index_dir)
    loaded = IndexStore(index_dir).load()

    assert result.n_files == 1
    assert loaded.chunks
    assert all(chunk.file_path == target.as_posix() for chunk in loaded.chunks)
