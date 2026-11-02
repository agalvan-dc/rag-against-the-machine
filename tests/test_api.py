"""Bonus 5 tests: local HTTP API.

Planned cases:
- ``/health`` reports readiness and the index fingerprint.
- ``/search`` returns ``MinimalSearchResults`` for a valid query.
- ``/answer`` returns ``MinimalAnswer`` grounded in the retrieved sources.
- Invalid bodies and empty queries return clear 4xx responses, not crashes.
"""
