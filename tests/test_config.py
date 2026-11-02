"""Tests for runtime configuration and CLI path resolution.

Planned cases:
- Default ``max_chunk_size`` is 2000 and values above it are rejected.
- ``k`` accepts 0 but rejects negatives.
- Relative dataset/output paths resolve from the project root.
- The logical ``data/raw/vllm-0.10.1/`` prefix is never normalised away.
- Bonus flags default to off.
"""
