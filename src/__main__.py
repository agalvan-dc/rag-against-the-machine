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

#Subagentsvalidalo todo y comprueba que la parte base obligatoria esta entera, porque hay misses en el reporte con las preguntas? hay alguna manera de que no haya misses y por otro lado porque o son preguntas perfectas o son misses? quiero generalizar esto para cualquier rango de preguntas no solo las de ejemplo. por otra parte quiero que sigas con el planning y me estimes cuantas horas llevo, cuantas me quedan y por donde deberia de seguir segun el planning
