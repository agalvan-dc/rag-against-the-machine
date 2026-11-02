"""Build the model context from retrieved sources.

Re-reads each half-open span from disk with the same UTF-8
``errors="replace"`` policy used during indexing, numbers the snippets and
packs them into the token budget of Qwen3-0.6B (truncation is by tokens, never
by characters). Keeps the mapping from each numbered snippet back to its
``MinimalSource`` so citations stay valid.

Must never read the ground-truth answer or the AnsweredQuestions datasets.

Used by: ``src.pipeline``, ``src.generation.llm``, ``src.cli`` (``answer``)
and ``src.api``.
"""
