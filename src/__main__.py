"""Module entry point: ``uv run python -m src <command>``."""

from __future__ import annotations

import fire

from src.cli import RagCLI


def main() -> None:
    """Dispatch the CLI through Python Fire.

    Expected user errors become a single clean line instead of a traceback.
    Tests call ``RagCLI`` methods directly and still see the original
    exceptions.
    """
    try:
        fire.Fire(RagCLI)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()
