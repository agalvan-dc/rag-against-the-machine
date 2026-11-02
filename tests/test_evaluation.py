"""Tests for local recall@k and IoU matching.

Planned cases:
- IoU is computed correctly for half-open spans, including disjoint ranges.
- A match requires the same ``file_path`` and IoU >= 0.05.
- Multi-source questions average recall across their ground-truth sources.
- recall@1/@3/@5/@10 are computed from the same ranked list.
- An empty student result yields recall 0 without crashing.
"""
