"""Corpus reading, chunking and optional parallel tokenisation.

A directory is read in deterministic walker order. Each file is decoded with
the shared :func:`src.utils.io.read_text`, routed to the Python, Markdown or
text chunker and converted into exact, bounded :class:`~src.chunking.Chunk`
objects.

For large corpora the work is CPU-bound (``ast.parse`` for Python files and
the code-aware tokenizer), so it can be spread over a process pool. Results
are returned in the original file order, which keeps the index deterministic.
Small inputs stay sequential: the pool is only created when there are enough
files to pay for its startup cost.

The functions here are used by ``src.indexing.indexer`` and by the read-only
preview helpers in ``src.indexing.inspection``.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.chunking import (
    MAX_CHUNK_SIZE,
    BaseChunker,
    Chunk,
    MarkdownChunker,
    PythonChunker,
    TextChunker,
)
from src.indexing.manifest import FileFingerprint, fingerprint_file
from src.indexing.tokenizer import Tokenizer
from src.indexing.walker import CorpusFile, CorpusWalker
from src.utils.io import read_text

_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
"""Extensions handled by the Markdown chunker instead of the text fallback."""

_PARALLEL_MIN_FILES = 64
"""Below this many files the process-pool startup is not worth its cost."""

_MAX_WORKERS = 8
"""Cap so very large machines do not spawn an excessive pool."""

_CHUNK_SIZE = 16
"""Files handed to one worker per scheduling round."""

_ChunkRow = tuple[str, int, int, str, str, str | None, str | None]
"""Picklable chunk fields: path, span, text, language, symbol, breadcrumb."""

_ChunkBatch = list[_ChunkRow]
_TokenBatch = list[list[str]]
_TermCounts = dict[str, int]
_CountBatch = list[_TermCounts]

_WORKER_TOKENIZER: Tokenizer | None = None
"""Tokenizer installed in each worker by the pool initializer."""


@dataclass(frozen=True)
class PreparedCorpus:
    """Everything the indexer needs from one pass over the corpus.

    Attributes:
        chunks: Chunks in deterministic file and source order.
        term_counts: Per-chunk term frequencies, aligned with ``chunks``.
        files: Logical path to content fingerprint for every read file.
    """

    chunks: list[Chunk]
    term_counts: list[_TermCounts]
    files: dict[str, FileFingerprint]


def chunker_for_path(
    path: str | Path,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> BaseChunker:
    """Return the chunker that the indexer would use for ``path``.

    Args:
        path: Corpus file name or logical path.
        max_chunk_size: Maximum characters per emitted chunk.

    Returns:
        :class:`PythonChunker` for ``.py``, :class:`MarkdownChunker` for
        Markdown and :class:`TextChunker` for everything else.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return PythonChunker(max_chunk_size=max_chunk_size)
    if suffix in _MARKDOWN_SUFFIXES:
        return MarkdownChunker(max_chunk_size=max_chunk_size)
    return TextChunker(max_chunk_size=max_chunk_size)


def collect_chunks(
    path: str | Path,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    max_files: int | None = None,
    workers: int | None = None,
) -> list[Chunk]:
    """Chunk one file or every indexable file under a directory.

    Args:
        path: File or corpus directory to inspect.
        max_chunk_size: Maximum characters per emitted chunk.
        max_files: Optional limit on the number of directory files read. It is
            ignored for a single file.
        workers: Number of worker processes. ``None`` uses the available CPUs
            for large directories and stays sequential for small ones; ``1``
            forces sequential processing.

    Returns:
        Chunks in deterministic file and source order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        NotADirectoryError: If a directory was expected but not found.
        ValueError: If a directory contains no indexable files or ``workers``
            is smaller than ``1``.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: '{target}'.")

    if target.is_file():
        text = read_text(target)
        chunker = chunker_for_path(target, max_chunk_size=max_chunk_size)
        return chunker.chunk(text, file_path=target.as_posix())

    files = _directory_files(target, max_files)
    resolved = _resolve_workers(workers, len(files))
    if resolved == 1:
        chunks: list[Chunk] = []
        for corpus_file in files:
            chunks.extend(_chunk_one(corpus_file, max_chunk_size))
        return chunks

    tasks = _tasks(files, max_chunk_size)
    chunks = []
    for rows in _pool_map(_chunk_file, tasks, resolved):
        chunks.extend(_chunks_from_rows(rows, max_chunk_size))
    return chunks


def chunk_and_tokenize(
    path: str | Path,
    tokenizer: Tokenizer,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    max_files: int | None = None,
    workers: int | None = None,
) -> tuple[list[Chunk], list[list[str]]]:
    """Chunk and tokenise a corpus in one deterministic pass.

    This is the hot path of indexing. Each worker reads a file, chunks it and
    tokenises its chunks with a copy of ``tokenizer``, so the expensive Python
    AST parsing and token extraction run in parallel. Chunks and token lists
    are returned in the same order as :func:`collect_chunks`.

    Args:
        path: File or corpus directory to read.
        tokenizer: Tokenizer whose rules are used for indexing.
        max_chunk_size: Maximum characters per emitted chunk.
        max_files: Optional limit on the number of directory files read. It is
            ignored for a single file.
        workers: Number of worker processes. ``None`` uses the available CPUs
            for large directories and stays sequential for small ones; ``1``
            forces sequential processing.

    Returns:
        ``(chunks, tokenized_docs)`` where ``tokenized_docs[i]`` belongs to
        ``chunks[i]``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a directory contains no indexable files or ``workers``
            is smaller than ``1``.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: '{target}'.")

    if target.is_file():
        chunks = collect_chunks(
            target,
            max_chunk_size=max_chunk_size,
        )
        return chunks, [tokenizer.tokenize_chunk(chunk) for chunk in chunks]

    files = _directory_files(target, max_files)
    resolved = _resolve_workers(workers, len(files))
    if resolved == 1:
        chunks = []
        docs: list[list[str]] = []
        for corpus_file in files:
            file_chunks = _chunk_one(corpus_file, max_chunk_size)
            chunks.extend(file_chunks)
            docs.extend(
                tokenizer.tokenize_chunk(chunk) for chunk in file_chunks
            )
        return chunks, docs

    tasks = _tasks(files, max_chunk_size)
    chunks = []
    docs = []
    for rows, file_docs in _pool_map(
        _chunk_and_tokenize_file,
        tasks,
        resolved,
        initializer=_init_worker,
        initargs=(tokenizer.copy(),),
    ):
        chunks.extend(_chunks_from_rows(rows, max_chunk_size))
        docs.extend(file_docs)
    return chunks, docs


def prepare_corpus(
    path: str | Path,
    tokenizer: Tokenizer,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    max_files: int | None = None,
    workers: int | None = None,
) -> PreparedCorpus:
    """Chunk, tokenise and fingerprint a corpus in one deterministic pass.

    This is the input stage of indexing. Workers also count term frequencies
    and hash the file they read, so the parent never walks or reads the corpus
    a second time and :meth:`BM25Index.build` can skip counting tokens again.

    Args:
        path: File or corpus directory to read.
        tokenizer: Tokenizer whose rules are used for indexing.
        max_chunk_size: Maximum characters per emitted chunk.
        max_files: Optional limit on the number of directory files read. It is
            ignored for a single file.
        workers: Number of worker processes. ``None`` uses the available CPUs
            for large directories and stays sequential for small ones; ``1``
            forces sequential processing.

    Returns:
        A :class:`PreparedCorpus` with aligned chunks and term counts plus the
        per-file fingerprints.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a directory contains no indexable files or ``workers``
            is smaller than ``1``.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: '{target}'.")

    if target.is_file():
        chunks = collect_chunks(target, max_chunk_size=max_chunk_size)
        logical = target.as_posix()
        return PreparedCorpus(
            chunks=chunks,
            term_counts=[_count(tokenizer, chunk) for chunk in chunks],
            files={logical: fingerprint_file(target)},
        )

    files = _directory_files(target, max_files)
    resolved = _resolve_workers(workers, len(files))
    if resolved == 1:
        chunks = []
        counts: list[_TermCounts] = []
        fingerprints: dict[str, FileFingerprint] = {}
        for corpus_file in files:
            file_chunks = _chunk_one(corpus_file, max_chunk_size)
            chunks.extend(file_chunks)
            counts.extend(_count(tokenizer, chunk) for chunk in file_chunks)
            fingerprints[corpus_file.logical_path] = fingerprint_file(
                corpus_file.absolute_path
            )
        return PreparedCorpus(chunks, counts, fingerprints)

    tasks = _tasks(files, max_chunk_size)
    chunks = []
    counts = []
    fingerprints = {}
    for rows, file_counts, logical, fingerprint in _pool_map(
        _prepare_file,
        tasks,
        resolved,
        initializer=_init_worker,
        initargs=(tokenizer.copy(),),
    ):
        chunks.extend(_chunks_from_rows(rows, max_chunk_size))
        counts.extend(file_counts)
        fingerprints[logical] = fingerprint
    return PreparedCorpus(chunks, counts, fingerprints)


def _count(tokenizer: Tokenizer, chunk: Chunk) -> _TermCounts:
    """Return the term frequencies of one chunk."""
    return dict(Counter(tokenizer.tokenize_chunk(chunk)))


def _directory_files(
    target: Path,
    max_files: int | None,
) -> list[CorpusFile]:
    """Return the indexable files in deterministic order."""
    files = list(CorpusWalker(target).walk())
    if max_files is not None:
        files = files[:max_files]
    return files


def _resolve_workers(workers: int | None, n_files: int) -> int:
    """Return the number of processes to use for ``n_files`` files."""
    if workers is not None:
        if workers < 1:
            raise ValueError("workers must be at least 1.")
        return min(workers, max(n_files, 1))
    if n_files < _PARALLEL_MIN_FILES:
        return 1
    return min(os.cpu_count() or 1, _MAX_WORKERS, n_files)


def _tasks(
    files: Iterable[CorpusFile],
    max_chunk_size: int,
) -> list[tuple[str, str, int]]:
    """Build picklable tasks for the process pool."""
    return [
        (item.logical_path, str(item.absolute_path), max_chunk_size)
        for item in files
    ]


def _chunk_one(corpus_file: CorpusFile, max_chunk_size: int) -> list[Chunk]:
    """Read and chunk one file in the current process."""
    text = read_text(corpus_file.absolute_path)
    chunker = chunker_for_path(
        corpus_file.logical_path,
        max_chunk_size=max_chunk_size,
    )
    return chunker.chunk(text, file_path=corpus_file.logical_path)


def _chunk_file(task: tuple[str, str, int]) -> _ChunkBatch:
    """Worker entry point: read and chunk one file."""
    logical_path, absolute_path, max_chunk_size = task
    text = read_text(absolute_path)
    chunker = chunker_for_path(logical_path, max_chunk_size=max_chunk_size)
    return _rows(chunker.chunk(text, file_path=logical_path))


def _init_worker(tokenizer: Tokenizer) -> None:
    """Install the shared tokenizer configuration in a worker process."""
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = tokenizer


def _chunk_and_tokenize_file(
    task: tuple[str, str, int],
) -> tuple[_ChunkBatch, _TokenBatch]:
    """Worker entry point: read, chunk and tokenise one file."""
    logical_path, absolute_path, max_chunk_size = task
    text = read_text(absolute_path)
    chunker = chunker_for_path(logical_path, max_chunk_size=max_chunk_size)
    chunks = chunker.chunk(text, file_path=logical_path)
    tokenizer = _WORKER_TOKENIZER
    if tokenizer is None:
        raise RuntimeError("worker tokenizer was not initialised.")
    return _rows(chunks), [tokenizer.tokenize_chunk(chunk) for chunk in chunks]


def _prepare_file(
    task: tuple[str, str, int],
) -> tuple[_ChunkBatch, _CountBatch, str, FileFingerprint]:
    """Worker entry point: read, chunk, count and fingerprint one file."""
    logical_path, absolute_path, max_chunk_size = task
    text = read_text(absolute_path)
    chunker = chunker_for_path(logical_path, max_chunk_size=max_chunk_size)
    chunks = chunker.chunk(text, file_path=logical_path)
    tokenizer = _WORKER_TOKENIZER
    if tokenizer is None:
        raise RuntimeError("worker tokenizer was not initialised.")
    return (
        _rows(chunks),
        [_count(tokenizer, chunk) for chunk in chunks],
        logical_path,
        fingerprint_file(absolute_path),
    )


def _rows(chunks: Iterable[Chunk]) -> _ChunkBatch:
    """Convert chunks to their picklable representation."""
    return [
        (
            chunk.file_path,
            chunk.first,
            chunk.last,
            chunk.text,
            chunk.lang,
            chunk.symbol,
            chunk.breadcrumb,
        )
        for chunk in chunks
    ]


def _chunks_from_rows(
    rows: Iterable[_ChunkRow],
    max_chunk_size: int,
) -> list[Chunk]:
    """Rebuild validated chunks from worker output."""
    return [
        Chunk(
            file_path=file_path,
            first=first,
            last=last,
            text=text,
            lang=lang,
            symbol=symbol,
            breadcrumb=breadcrumb,
            max_chunk_size=max_chunk_size,
        )
        for (
            file_path,
            first,
            last,
            text,
            lang,
            symbol,
            breadcrumb,
        ) in rows
    ]


def _pool_map(
    function: Callable[..., Any],
    tasks: list[tuple[str, str, int]],
    workers: int,
    *,
    initializer: Callable[..., object] | None = None,
    initargs: tuple[Any, ...] = (),
) -> Iterator[Any]:
    """Map ``function`` over ``tasks`` in order, using a process pool."""
    methods = mp.get_all_start_methods()
    context = mp.get_context("fork" if "fork" in methods else methods[0])
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=initializer,
        initargs=initargs,
    ) as pool:
        yield from pool.map(function, tasks, chunksize=_CHUNK_SIZE)
