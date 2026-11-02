"""Path and extension policy.

Resolves CLI paths against the project root, preserves the logical
``data/raw/vllm-0.10.1/`` prefix verbatim, maps file extensions to the right
chunking strategy/language and decides which files are text-like. No corpus,
dataset or output path is hard-coded: defaults belong to ``src.config``.

Used by: ``src.indexing.walker``, ``src.indexing.indexer``,
``src.pipeline`` and ``src.cli``.
"""
