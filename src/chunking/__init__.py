"""Chunking strategies for the indexed corpus.

Holds the two mandatory, independent segmentation strategies: Python code
chunking (``python_chunker``) and Markdown/text chunking
(``markdown_chunker`` plus the generic ``text_chunker`` fallback). The rest of
the pipeline depends only on the shared ``Chunk`` model from
``src.chunking.base``, never on a concrete chunker.
"""

from __future__ import annotations

from .base import MAX_CHUNK_SIZE, BaseChunker, Chunk, line_windows
from .markdown_chunker import MarkdownChunker
from .python_chunker import PythonChunker
from .text_chunker import TextChunker

__all__ = [
    "BaseChunker",
    "Chunk",
    "MAX_CHUNK_SIZE",
    "MarkdownChunker",
    "PythonChunker",
    "TextChunker",
    "line_windows",
]
