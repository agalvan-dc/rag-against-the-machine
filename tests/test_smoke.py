"""Smoke tests for the initial repository skeleton."""

from __future__ import annotations

import src
from src.cli import RagCLI


def test_package_has_version() -> None:
    """The package exposes a version string."""
    assert isinstance(src.__version__, str)
    assert src.__version__


def test_cli_version() -> None:
    """The placeholder CLI exposes a version command."""
    assert RagCLI().version().startswith("rag-against-the-machine ")
