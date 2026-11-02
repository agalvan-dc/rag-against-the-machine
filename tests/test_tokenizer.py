"""Tests for the code-aware tokenizer.

Planned cases:
- ``trust_remote_code`` yields the full identifier and its parts.
- ``Qwen3ForCausalLM`` splits into useful camelCase tokens.
- ``FP8_MIN`` and similar constants keep their identifier form.
- Path, symbol and breadcrumb tokens are added for scoring.
- The same text tokenises identically at index and query time.
"""
