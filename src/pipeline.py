"""High-level pipelines that glue the RAG stages together.

Implements the batch workflows behind the CLI commands ``search_dataset``,
``answer_dataset`` and ``evaluate``: load a dataset, load the persisted index
once, iterate with tqdm, and write the exact ``StudentSearchResults`` /
``StudentSearchResultsAndAnswer`` JSON contracts to the requested directory.

Planned contents:
- ``run_search_dataset``: dataset -> retrieval -> JSON output.
- ``run_answer_dataset``: search results -> context -> Qwen3 -> JSON output.
- ``run_evaluate``: student results + ground truth -> local recall@k.
- Output-directory creation and atomic JSON writes.
- Per-question error isolation so one malformed row never aborts the batch.

Used by: ``src.cli``. It must never import or invoke the moulinette.
"""
