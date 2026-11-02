"""Indexing orchestration.

Walks the corpus, selects the Python, Markdown or generic chunker, tokenises
every chunk, builds the BM25 index, optionally computes semantic embeddings
and persists everything through ``src.indexing.store``. Reports progress with
tqdm bars for chunking and tokenising and prints a final summary with files,
chunks and elapsed time.

Also handles the optional incremental mode: it delegates change detection to
``src.indexing.incremental`` and re-chunks only files that changed, preserving
the other chunks and postings.

Used by: the ``index`` CLI command and ``tests.test_indexer``.
"""
