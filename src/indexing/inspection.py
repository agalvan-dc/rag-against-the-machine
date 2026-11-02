"""Read-only index inspection helpers.

Reads the manifest and stored chunks to report file and chunk counts, average
chunk length, BM25 parameters and top terms, and to print the exact original
text behind a chunk id or a ``--path --offset`` pair. Used by the ``stats``
and ``show_chunk`` CLI commands to debug the index without opening binary
files by hand.

This module never mutates the index and never depends on the ground-truth
datasets.
"""
