"""Command-line interface.

The real commands (index, search, search_dataset, answer, answer_dataset,
evaluate and serve) are implemented in the milestones defined in PLANNING.md.
This skeleton only exists so that `uv run python -m src --help`, `make lint`
and the smoke tests work from the first commit.
"""

from __future__ import annotations


class RagCLI:
    """Fire entry point for the RAG pipeline."""

    def version(self) -> str:
        """Print the project version."""
        from src import __version__

        return f"rag-against-the-machine {__version__}"
