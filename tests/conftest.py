"""Shared pytest fixtures.

Planned fixtures:
- Temporary corpus/index directories that never touch the real ``data/`` tree.
- Small synthetic Python, Markdown and text files with known character spans.
- A pre-built toy index used by retrieval and CLI tests.
- Helpers to load the public datasets only when an integration test explicitly
  requests them (skipped when ``data/datasets`` is absent).

Tests must never depend on model downloads, the moulinette or the ground-truth
answers unless they are explicitly marked ``slow`` or ``integration``.
"""
