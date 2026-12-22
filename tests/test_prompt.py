"""Tests for grounded prompt rendering."""

from __future__ import annotations

from src.generation.context import BuiltContext, ContextSnippet
from src.generation.prompt import build_messages, render_context
from src.models import MinimalSource


def _context() -> BuiltContext:
    source = MinimalSource(
        file_path="data/raw/vllm-0.10.1/a.py",
        first_character_index=0,
        last_character_index=10,
    )
    snippet = ContextSnippet(
        index=1,
        source=source,
        text="def alpha():\n    pass",
        char_count=22,
        estimated_tokens=6,
    )
    return BuiltContext(
        snippets=[snippet],
        total_chars=22,
        total_estimated_tokens=6,
        truncated=False,
    )


def test_render_context_includes_number_and_source() -> None:
    """The model needs a stable way to refer to each snippet."""
    rendered = render_context(_context())

    assert "[1]" in rendered
    assert "data/raw/vllm-0.10.1/a.py" in rendered
    assert "def alpha()" in rendered


def test_build_messages_includes_question_and_grounding_instruction() -> None:
    """The prompt must ask the model to answer only from provided sources."""
    messages = build_messages("What does alpha do?", _context())

    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    user = messages[-1]["content"].lower()
    assert "what does alpha do?" in user
    assert "context" in user or "sources" in user
    assert "only" in user
