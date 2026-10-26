"""Module entry point: ``uv run python -m src <command>``."""

from __future__ import annotations

import fire

from src.cli import RagCLI


def main() -> None:
    """Dispatch the CLI through Python Fire."""
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()
