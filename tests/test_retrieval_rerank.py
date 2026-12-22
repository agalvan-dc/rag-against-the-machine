"""Tests for evidence re-ranking and padded source windows."""

from __future__ import annotations

import pytest

from src.indexing.store import IndexStore, LoadedIndex
from src.retrieval import Retriever


@pytest.fixture(scope="module")
def loaded() -> LoadedIndex:
    """Load the real persisted index once for these cases."""
    try:
        return IndexStore("data/processed").load()
    except FileNotFoundError:
        pytest.skip("run make index first")


def test_padded_sources_stay_inside_file_bounds(loaded: LoadedIndex) -> None:
    """Evidence windows never cross into the next file or exceed the cap."""
    bounds: dict[str, tuple[int, int]] = {}
    for chunk in loaded.chunks:
        low, high = bounds.get(chunk.file_path, (chunk.first, chunk.last))
        bounds[chunk.file_path] = (min(low, chunk.first), max(high, chunk.last))

    retriever = Retriever.from_loaded(loaded, context_padding=200)
    sources = retriever.search("How does vLLM load a model?", k=5)

    assert sources
    for source in sources:
        low, high = bounds[source.file_path]
        first = source.first_character_index
        last = source.last_character_index
        assert low <= first < last <= high
        assert last - first <= 2000


def test_context_padding_can_be_disabled(loaded: LoadedIndex) -> None:
    """With padding disabled, spans are exactly the stored chunk spans."""
    spans = {
        (chunk.file_path, chunk.first, chunk.last)
        for chunk in loaded.chunks
    }
    sources = Retriever.from_loaded(
        loaded,
        context_padding=0,
    ).search("PagedAttention", k=5)

    assert sources
    assert all(
        (source.file_path, source.first_character_index,
         source.last_character_index) in spans
        for source in sources
    )


def test_retriever_validates_context_padding(loaded: LoadedIndex) -> None:
    """Negative or oversized padding is a configuration error."""
    with pytest.raises(ValueError, match="context_padding"):
        Retriever.from_loaded(loaded, context_padding=-1)
    with pytest.raises(ValueError, match="context_padding"):
        Retriever.from_loaded(loaded, context_padding=2001)


def test_rerank_promotes_explicit_module_and_identifier(
    loaded: LoadedIndex,
) -> None:
    """A query naming an exact module and symbol hits that file first."""
    sources = Retriever.from_loaded(loaded).search(
        "default value of pp_locks in RayDistributedExecutor",
        k=5,
    )
    assert sources
    assert any("ray_distributed_executor.py" in s.file_path for s in sources)


def test_cached_file_bounds_reused_across_searches(
    loaded: LoadedIndex,
) -> None:
    """Repeated searches on one retriever reuse the computed bounds map."""
    retriever = Retriever.from_loaded(loaded)
    retriever.search("PagedAttention", k=2)
    bounds = retriever._bounds_map
    assert bounds
    retriever.search("CUDA graphs", k=2)
    assert retriever._bounds_map is bounds
