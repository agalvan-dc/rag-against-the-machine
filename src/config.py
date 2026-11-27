"""Runtime configuration and defaults for the RAG pipeline.

Centralises every tunable used by the stages: corpus, index, dataset and
output paths, chunk sizes, BM25 parameters, retrieval defaults and the
optional bonus toggles. Values arrive from the CLI (Python Fire) and fall
back to the defaults declared here, so no corpus path, dataset path or
question id is hard-coded in the implementation.

Planned contents:
- Configuration objects for indexing, retrieval, generation and serving.
- Helpers that resolve CLI paths against the project root without changing
  the logical ``data/raw/vllm-0.10.1/`` prefix.
- Validation for ``max_chunk_size`` (1..2000), ``k`` (>= 0) and other
  user-provided values, with actionable error messages.

Used by: ``src.cli``, ``src.pipeline``, ``src.indexing``, ``src.retrieval``.
"""

from __future__ import annotations

DEFAULT_CORPUS_DIR = "data/raw/vllm-0.10.1"
"""Corpus root expected by the subject and the evaluator."""

DEFAULT_INDEX_DIR = "data/processed"
"""Directory holding the persisted index generation."""
