"""Local retrieval metrics for iteration and tests.

Computes recall@k by matching a retrieved source against a ground-truth source
when both point to the same ``file_path`` verbatim and their half-open
character ranges overlap with IoU >= 0.05. Supports one or several
ground-truth sources per question and reports macro averages.

The official score is produced by the provided moulinette during the defense;
this module exists for fast local feedback and unit tests. Nothing in
``src/`` may import or execute the moulinette.

Planned contents:
- IoU and overlap helpers for half-open spans.
- Per-question recall and aggregate recall@1/@3/@5/@10.
- Human-readable reports used by the ``evaluate`` command.

Used by: ``src.pipeline``, ``src.cli`` and ``tests.test_evaluation``.
"""
