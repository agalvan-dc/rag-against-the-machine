"""Unified tests for single-query retrieval and its CLI surface.

One suite covers every retrieval case: deterministic top-k ranking, valid
spans, verbatim logical paths, the ``k`` cap, degenerate queries, controlled
errors, one lazy index load per instance and the ``RagCLI.search`` output.

The fixtures build one tiny real index once. Unit-style cases inject the
resulting ``LoadedIndex`` with ``Retriever.from_loaded``; integration-style
cases use the persisted index directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.cli import RagCLI
from src.indexing.store import IndexStore, LoadedIndex
from src.models import StudentSearchResults
from src.retrieval import Retriever


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one tiny real index shared by every test in this module."""
    root = tmp_path_factory.mktemp("retrieval")
    corpus = root / "corpus"
    corpus.mkdir()
    (corpus / "a.py").write_text(
        "def alpha():\n    return 1\n",
        encoding="utf-8",
    )
    (corpus / "b.md").write_text(
        "# Beta\n\nbeta beta\n",
        encoding="utf-8",
    )
    built = root / "index"
    RagCLI().index(
        max_chunk_size=2000,
        corpus_dir=str(corpus),
        index_dir=str(built),
        workers=1,
    )
    return built


@pytest.fixture(scope="module")
def loaded(index_dir: Path) -> LoadedIndex:
    """Load the tiny index once and expose it for injected retrievers."""
    return IndexStore(index_dir).load()


def test_search_ranks_expected_file_and_is_deterministic(
    index_dir: Path,
) -> None:
    """The same query produces the same ranking, led by the matching file."""
    retriever = Retriever(index_dir)

    first = retriever.search("alpha", k=2)
    second = retriever.search("alpha", k=2)

    assert first == second
    assert first
    assert first[0].file_path == "corpus/a.py"


def test_search_sources_have_valid_spans(
    index_dir: Path,
    loaded: LoadedIndex,
) -> None:
    """Every emitted source respects the half-open span and size limits."""
    sources = Retriever(index_dir).search("alpha beta", k=10)

    assert sources
    for source in sources:
        first = source.first_character_index
        last = source.last_character_index
        assert 0 <= first < last
        assert last - first <= loaded.manifest.max_chunk_size <= 2000


def test_search_preserves_logical_file_path_verbatim(
    loaded: LoadedIndex,
) -> None:
    """Paths come straight from the stored chunk: no resolve, no rewriting."""
    sources = Retriever.from_loaded(loaded).search("beta", k=10)
    stored = {chunk.file_path for chunk in loaded.chunks}

    assert sources
    for source in sources:
        assert source.file_path in stored
        assert not source.file_path.startswith("/")
        assert ".." not in source.file_path


def test_search_never_returns_more_than_k(index_dir: Path) -> None:
    """The final cap is applied after scoring and deduplication."""
    assert len(Retriever(index_dir).search("alpha beta", k=1)) <= 1


def test_search_rejects_negative_k(index_dir: Path) -> None:
    """A negative k is a caller error, not an empty result."""
    with pytest.raises(ValueError, match="k must be non-negative"):
        Retriever(index_dir).search("alpha", k=-1)


@pytest.mark.parametrize(
    ("query", "k"),
    [("", 5), ("   ", 5), ("alpha", 0)],
)
def test_search_returns_empty_without_loading(query: str, k: int) -> None:
    """Empty queries and k=0 short-circuit before any disk access."""
    retriever = Retriever("/definitely/not/an/index")

    assert retriever.search(query, k) == []


def test_search_nonsense_query_returns_empty(loaded: LoadedIndex) -> None:
    """A query with no indexed term returns no results, no exception."""
    assert Retriever.from_loaded(loaded).search("qzxwv unlikelyterm", k=5) == []


def test_search_missing_index_is_actionable(tmp_path: Path) -> None:
    """A missing index explains how to build it."""
    with pytest.raises(FileNotFoundError, match="Index not found"):
        Retriever(tmp_path / "missing").search("alpha", k=5)


def test_search_loads_index_only_once_per_instance(
    index_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading is lazy and cached across searches of one retriever."""
    calls: list[Path] = []
    real_load = IndexStore.load

    def counting_load(store: IndexStore) -> LoadedIndex:
        calls.append(store.index_dir)
        return real_load(store)

    monkeypatch.setattr(IndexStore, "load", counting_load)
    retriever = Retriever(index_dir)

    retriever.search("alpha", k=1)
    retriever.search("beta", k=1)

    assert len(calls) == 1


def test_from_loaded_never_touches_disk(
    loaded: LoadedIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An injected index makes the retriever completely disk-free."""

    def fail_load(store: IndexStore) -> LoadedIndex:
        raise AssertionError("from_loaded must not call IndexStore.load")

    monkeypatch.setattr(IndexStore, "load", fail_load)

    assert Retriever.from_loaded(loaded).search("alpha", k=3)


def test_to_source_enforces_the_configured_size_cap(
    loaded: LoadedIndex,
) -> None:
    """A chunk longer than the configured cap is rejected before output."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        Retriever.from_loaded(loaded, max_chunk_size=1).search("alpha", k=1)


def test_cli_search_prints_path_and_span(index_dir: Path) -> None:
    """Plain text output is one ``path [first:last]`` line per source."""
    output = RagCLI().search("alpha", k=1, index_dir=str(index_dir))

    assert re.fullmatch(r"corpus/a\.py \[\d+:\d+\]", output)


def test_cli_search_json_is_valid_student_results(index_dir: Path) -> None:
    """``--json`` emits the exact StudentSearchResults contract."""
    output = RagCLI().search(
        "beta",
        k=2,
        index_dir=str(index_dir),
        json=True,
    )
    parsed = StudentSearchResults.model_validate_json(output)

    assert parsed.k == 2
    assert len(parsed.search_results) == 1
    assert parsed.search_results[0].question == "beta"
    assert parsed.search_results[0].question_id
    assert parsed.search_results[0].retrieved_sources


@pytest.mark.parametrize(
    ("query", "k"),
    [("", 5), ("alpha", 0)],
)
def test_cli_search_returns_placeholder_for_empty_results(
    query: str,
    k: int,
    index_dir: Path,
) -> None:
    """An empty ranking prints a readable placeholder, never a blank line."""
    assert RagCLI().search(query, k=k, index_dir=str(index_dir)) == (
        "(no results)"
    )


def test_cli_search_missing_index_raises(tmp_path: Path) -> None:
    """The CLI lets the actionable IndexStore error reach the user."""
    with pytest.raises(FileNotFoundError, match="Index not found"):
        RagCLI().search("alpha", k=1, index_dir=str(tmp_path / "missing"))
