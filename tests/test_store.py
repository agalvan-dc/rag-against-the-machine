"""Tests for index persistence and validation.

Planned cases:
- Save/load round-trips chunks, postings and manifest unchanged.
- Writes are atomic: a simulated failure leaves no partial index.
- A corrupt or truncated manifest raises an actionable error.
- A fingerprint mismatch is detected.
- ``chunks.jsonl`` preserves paths and character spans verbatim.
"""
