"""Prompt templates for grounded answering.

Contains the system and user templates, the numbered-context format, the
instruction to answer only from the provided sources and the handling needed
to disable Qwen3 thinking mode (``enable_thinking=False`` or ``/no_think``).
Kept separate from model loading so prompt experiments do not touch
``src/generation/llm.py``.

Used by: ``src.generation.llm`` and ``tests.test_answer`` (prompt snapshots).
"""
