"""Logging and user-facing error reporting.

Configures a compact logger for the CLI, keeps tqdm progress bars readable and
wraps expected failures (missing index, malformed JSON, invalid ``k`` or
``max_chunk_size``, empty datasets) into actionable messages with non-zero
exit codes. Unexpected bugs still surface, but normal misuse never produces a
raw traceback.

Used by: every CLI command and the long-running indexing/retrieval stages.
"""
