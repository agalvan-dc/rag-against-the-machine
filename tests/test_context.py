"""Tests for context building from retrieved sources.

The generation layer must read only the retrieved spans from disk, preserve
their order, and package them into numbered snippets with a size budget.
"""

from __future__ import annotations

from pathlib import Path

from src.generation.context import build_context, read_source_text
from src.models import MinimalSource


def test_read_source_text_returns_exact_half_open_span(tmp_path: Path) -> None:
    """Reading uses the same half-open contract as indexing/retrieval."""
    path = tmp_path / "sample.py"
    path.write_text("0123456789", encoding="utf-8")
    source = MinimalSource(
        file_path=path.name,
        first_character_index=2,
        last_character_index=5,
    )

    text = read_source_text(source, project_root=tmp_path)

    assert text == "234"


def test_build_context_numbers_sources_in_order(tmp_path: Path) -> None:
    """Snippets keep retrieval order and expose source metadata."""
    (tmp_path / "a.txt").write_text("alpha text", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta text", encoding="utf-8")
    sources = [
        MinimalSource(
            file_path="a.txt", first_character_index=0, last_character_index=5
        ),
        MinimalSource(
            file_path="b.txt", first_character_index=0, last_character_index=4
        ),
    ]

    context = build_context(sources, project_root=tmp_path, max_chars_per_source=2000)

    assert [snippet.index for snippet in context.snippets] == [1, 2]
    assert [s.source.file_path for s in context.snippets] == ["a.txt", "b.txt"]
    assert context.snippets[0].text == "alpha"
    assert context.snippets[1].text == "beta"


def test_build_context_respects_per_source_char_cap(tmp_path: Path) -> None:
    """No snippet should exceed the configured per-source character cap."""
    (tmp_path / "a.txt").write_text("abcdefghij", encoding="utf-8")
    sources = [
        MinimalSource(
            file_path="a.txt", first_character_index=0, last_character_index=10
        )
    ]

    context = build_context(sources, project_root=tmp_path, max_chars_per_source=4)

    assert len(context.snippets) == 1
    assert len(context.snippets[0].text) <= 4


def test_build_context_uses_tokenizer_budget(tmp_path: Path) -> None:
    """Token budget should truncate using tokenizer ids when provided."""

    class _Tok:
        def encode(
            self, text: str, add_special_tokens: bool = False
        ) -> list[str]:
            return text.split()

        def decode(
            self, ids: list[str], skip_special_tokens: bool = True
        ) -> str:
            return " ".join(ids)

    (tmp_path / "a.txt").write_text(
        "one two three four five six", encoding="utf-8"
    )
    source = MinimalSource(
        file_path="a.txt", first_character_index=0, last_character_index=27
    )
    context = build_context(
        [source],
        project_root=tmp_path,
        max_total_tokens=3,
        tokenizer=_Tok(),
    )
    assert context.snippets[0].text == "one two three"
    assert context.snippets[0].estimated_tokens == 3
    assert context.truncated is False
