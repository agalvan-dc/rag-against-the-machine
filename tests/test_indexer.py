"""End-to-end tests for the indexing orchestration.

Planned cases:
- A tiny corpus produces the expected ``chunks.jsonl``/manifest layout.
- Python, Markdown and text files select the right chunker.
- The CLI rejects ``max_chunk_size`` outside 1..2000 without a traceback.
- An empty corpus and a missing corpus directory are handled gracefully.
- Indexing the public corpus completes in under the 5-minute budget (marked
  ``slow`` and skipped by default unless explicitly requested).
"""
