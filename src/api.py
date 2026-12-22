"""Bonus 5: local HTTP API.

Exposes the index and the generation stage through a small FastAPI
application so the system can be driven by something other than the CLI.
The server is started by ``python -m src serve`` (``make serve``) and is
published from the Docker container on port 8000.

Planned endpoints:
- ``/health``: readiness and index fingerprint.
- ``/search``: query + k -> ``MinimalSearchResults``.
- ``/answer``: query + k -> ``MinimalAnswer`` grounded in retrieved sources.

Request and response bodies reuse the pydantic models from ``src.models``.
The API is opt-in and must not affect the mandatory CLI behaviour.

Used by: ``src.cli`` (``serve`` command) and ``tests.test_api``.
"""

from __future__ import annotations

from typing import Any

from src.config import DEFAULT_INDEX_DIR


def create_app(
    *,
    index_dir: str = DEFAULT_INDEX_DIR,
    model_name: str = "Qwen/Qwen3-0.6B",
) -> Any:
    """Create the FastAPI application (lazy import, optional dependency)."""
    raise NotImplementedError("Bonus 5: local HTTP API is not implemented yet")


def health() -> dict[str, object]:
    """Report readiness and the loaded index fingerprint."""
    raise NotImplementedError("Bonus 5: local HTTP API is not implemented yet")


def search_endpoint(query: str, k: int = 5) -> dict[str, object]:
    """Search endpoint returning MinimalSearchResults."""
    raise NotImplementedError("Bonus 5: local HTTP API is not implemented yet")


def answer_endpoint(query: str, k: int = 5) -> dict[str, object]:
    """Answer endpoint returning MinimalAnswer."""
    raise NotImplementedError("Bonus 5: local HTTP API is not implemented yet")


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> None:
    """Run the local API server (uvicorn)."""
    raise NotImplementedError("Bonus 5: local HTTP API is not implemented yet")
