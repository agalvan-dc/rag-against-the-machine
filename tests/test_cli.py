"""Tests for the Python Fire CLI surface.

Planned cases:
- ``index``, ``search``, ``search_dataset``, ``answer``, ``answer_dataset``,
  ``evaluate``, ``stats`` and ``show_chunk`` are exposed as commands.
- Empty queries, ``k = 0``, missing files and malformed JSON never traceback.
- Outputs are written to the requested ``--save_directory``.
- ``serve`` is opt-in and does not start during normal commands.
"""
