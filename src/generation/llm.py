"""Qwen/Qwen3-0.6B loading and text generation.

Loads the tokenizer and ``AutoModelForCausalLM`` lazily on first use with a
CPU-friendly dtype, applies the chat template in non-thinking mode, generates
deterministically and returns the answer text. If the model cannot load or
returns empty content, an extractive fallback builds an answer from the
retrieved snippets instead of crashing.

The model is required by the subject and must remain the default; alternative
models are only acceptable if the whole pipeline still works with Qwen3-0.6B.

Used by: ``src.pipeline``, ``src.cli`` (``answer``/``answer_dataset``) and
``src.api``.
"""
