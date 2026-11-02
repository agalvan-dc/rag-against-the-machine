"""Tests for context building and answer generation without a real model.

Planned cases:
- Context snippets are read from the exact stored spans.
- The token budget is respected and truncation never splits a source path.
- The prompt includes numbered sources and disables thinking mode.
- A mocked LLM returns a valid ``MinimalAnswer``.
- Model-load or empty-generation failures fall back to an extractive answer.
- Tests must not download weights; the real model run is marked ``slow``.
"""
