"""Tests for read-only index inspection helpers.

Planned cases:
- ``stats`` reports coherent file/chunk counts and BM25 parameters.
- ``show_chunk`` prints the exact original text for a chunk id.
- ``--path --offset`` resolves the expected span.
- Unknown chunk ids and out-of-range offsets produce clear errors.
"""
