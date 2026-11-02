"""Tests for dataset search/answer orchestration.

Planned cases:
- ``search_dataset`` writes a valid ``StudentSearchResults`` JSON.
- ``answer_dataset`` writes a valid ``StudentSearchResultsAndAnswer`` JSON.
- Output directories are created automatically.
- Question ids and questions are preserved from the input dataset.
- A malformed row is reported without aborting the whole batch.
"""
