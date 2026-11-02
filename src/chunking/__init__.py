"""Chunking strategies for the indexed corpus.

Holds the two mandatory, independent segmentation strategies: Python code
chunking (``python_chunker``) and Markdown/text chunking
(``markdown_chunker`` plus the generic ``text_chunker`` fallback). The rest of
the pipeline depends only on the shared ``Chunk`` model from
``src.chunking.base``, never on a concrete chunker.
"""
