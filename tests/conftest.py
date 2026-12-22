"""Pytest configuration.

Tests stay autonomous: each module builds the tiny synthetic corpus or index
it needs with ``tmp_path`` / ``tmp_path_factory``, so nothing here touches
``data/``, downloads a model or reads the ground-truth datasets. The only
shared integration point is the small index under ``data/processed`` used by
``test_retrieval_rerank.py``, which is skipped when absent.
"""
