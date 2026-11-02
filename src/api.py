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
