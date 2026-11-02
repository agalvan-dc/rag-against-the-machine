"""Tests for the shared ``Chunk`` model and its invariants."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from src.chunking.base import MAX_CHUNK_SIZE, Chunk

FILE = "data/raw/vllm-0.10.1/tests/sample.py"


def test_valid_chunk_derives_length_and_id() -> None:
    """A valid chunk exposes its length and a stable identifier."""
    chunk = Chunk(file_path=FILE, first=2, last=6, text="cdef")
    assert chunk.length == 4
    assert chunk.text == "cdef"
    assert chunk.chunk_id.startswith("chunk-")
    assert len(chunk.chunk_id) == len("chunk-") + 16
    assert MAX_CHUNK_SIZE == 2000


def test_chunk_id_is_stable_for_identical_content() -> None:
    """Identical path, span, language and text produce the same id."""
    first = Chunk(file_path=FILE, first=0, last=3, text="abc")
    second = Chunk(file_path=FILE, first=0, last=3, text="abc")
    assert first.chunk_id == second.chunk_id
    assert first == second


def test_chunk_id_changes_with_identity_fields() -> None:
    """Changing the path, span, language or text changes the id."""
    base = Chunk(file_path=FILE, first=0, last=3, text="abc")
    other_path = Chunk(file_path="other.py", first=0, last=3, text="abc")
    other_span = Chunk(file_path=FILE, first=1, last=4, text="bcd")
    other_text = Chunk(file_path=FILE, first=0, last=3, text="abd")
    other_lang = Chunk(
        file_path=FILE,
        first=0,
        last=3,
        text="abc",
        lang="python",
    )
    identifiers = {
        base.chunk_id,
        other_path.chunk_id,
        other_span.chunk_id,
        other_text.chunk_id,
        other_lang.chunk_id,
    }
    assert len(identifiers) == 5


def test_from_span_slices_the_original_text() -> None:
    """The factory copies exactly the requested half-open span."""
    original = "alpha beta gamma"
    chunk = Chunk.from_span(
        original,
        file_path=FILE,
        first=6,
        last=10,
        lang="python",
        symbol="beta",
        breadcrumb="Docs > Sample",
    )
    assert chunk.text == "beta"
    assert chunk.text == original[chunk.first:chunk.last]
    assert chunk.symbol == "beta"
    assert chunk.breadcrumb == "Docs > Sample"
    assert chunk.lang == "python"


def test_from_span_rejects_invalid_ranges() -> None:
    """A range outside the original text cannot create a chunk."""
    original = "abcdef"
    with pytest.raises(ValueError, match="outside"):
        Chunk.from_span(original, file_path=FILE, first=-1, last=2)
    with pytest.raises(ValueError, match="outside"):
        Chunk.from_span(original, file_path=FILE, first=0, last=7)
    with pytest.raises(ValueError, match="outside"):
        Chunk.from_span(original, file_path=FILE, first=3, last=3)


def test_from_span_honours_the_configured_size() -> None:
    """A chunk larger than the configured limit is rejected."""
    with pytest.raises(ValueError, match="exceeds max_chunk_size"):
        Chunk.from_span(
            "abcdefghij",
            file_path=FILE,
            first=0,
            last=10,
            max_chunk_size=5,
        )


def test_chunk_rejects_invalid_fields() -> None:
    """Empty paths, empty languages and inverted spans are rejected."""
    with pytest.raises(ValueError, match="file_path"):
        Chunk(file_path="", first=0, last=1, text="a")
    with pytest.raises(ValueError, match="lang"):
        Chunk(file_path=FILE, first=0, last=1, text="a", lang="")
    with pytest.raises(ValueError, match="first"):
        Chunk(file_path=FILE, first=-1, last=1, text="ab")
    with pytest.raises(ValueError, match="smaller"):
        Chunk(file_path=FILE, first=1, last=1, text="")


def test_chunk_rejects_text_span_mismatch() -> None:
    """The text must always have exactly the span length."""
    with pytest.raises(ValueError, match="text length"):
        Chunk(file_path=FILE, first=0, last=3, text="ab")


def test_chunk_rejects_oversized_text() -> None:
    """The hard 2000-character limit is enforced by the model itself."""
    text = "a" * (MAX_CHUNK_SIZE + 1)
    with pytest.raises(ValueError, match="exceeds max_chunk_size"):
        Chunk(file_path=FILE, first=0, last=len(text), text=text)


def test_chunk_rejects_invalid_max_chunk_size() -> None:
    """The configured limit must stay within the subject bound."""
    with pytest.raises(ValueError, match="max_chunk_size"):
        Chunk(
            file_path=FILE,
            first=0,
            last=1,
            text="a",
            max_chunk_size=0,
        )
    with pytest.raises(ValueError, match="max_chunk_size"):
        Chunk(
            file_path=FILE,
            first=0,
            last=1,
            text="a",
            max_chunk_size=MAX_CHUNK_SIZE + 1,
        )


def test_chunk_term_frequencies_are_optional_and_immutable() -> None:
    """Term frequencies are stored read-only and default to empty."""
    plain = Chunk(file_path=FILE, first=0, last=3, text="abc")
    assert dict(plain.tf) == {}

    scored = Chunk(
        file_path=FILE,
        first=0,
        last=3,
        text="abc",
        tf={"abc": 2, "a": 1},
    )
    assert dict(scored.tf) == {"abc": 2, "a": 1}
    with pytest.raises(TypeError):
        cast(dict[str, int], scored.tf)["new"] = 1


def test_chunk_rejects_invalid_term_frequencies() -> None:
    """Negative or empty terms cannot be used for scoring."""
    with pytest.raises(ValueError, match="tf values"):
        Chunk(
            file_path=FILE,
            first=0,
            last=1,
            text="a",
            tf={"a": -1},
        )


def test_search_text_includes_metadata_without_touching_the_span() -> None:
    """Metadata enriches search text but never changes the stored span."""
    chunk = Chunk(
        file_path=FILE,
        first=0,
        last=3,
        text="abc",
        symbol="load_model",
        breadcrumb="Features > LoRA",
    )
    assert chunk.text == "abc"
    assert chunk.first == 0
    assert chunk.last == 3
    assert "abc" in chunk.search_text
    assert FILE in chunk.search_text
    assert "load_model" in chunk.search_text
    assert "Features > LoRA" in chunk.search_text


def test_chunk_is_frozen() -> None:
    """A chunk cannot be mutated after construction."""
    chunk = Chunk(file_path=FILE, first=0, last=3, text="abc")
    with pytest.raises(FrozenInstanceError):
        setattr(chunk, "first", 1)
