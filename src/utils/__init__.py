"""Shared helpers used by every stage.

Pure, dependency-light utilities for file I/O, text offsets, path policy and
logging. Keeping them in one package avoids duplicating the subtle parts
(UTF-8 decoding, half-open spans, atomic writes) across chunking, indexing,
retrieval and generation.
"""
