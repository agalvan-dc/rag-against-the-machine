"""Serialisation of the index artifacts.

Two formats live here:

* ``chunks.jsonl`` rows, one exact span and its metadata per line;
* ``bm25.json.gz``, the canonical JSON payload compressed with a fixed
  timestamp so repeated builds over the same corpus produce identical bytes.

Keeping the conversions out of :mod:`src.indexing.store` makes the persistence
class easier to read and lets tests exercise the serialisers in isolation.
"""

from __future__ import annotations

import gzip
import io
import json
import multiprocessing as mp
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.chunking import Chunk
from src.utils.io import atomic_write_bytes, atomic_write_text

from .lexical import BM25Index
from .validation import (
    _as_int,
    _as_mapping,
    _as_optional_str,
    _as_str,
)

_GZIP_LEVEL = 1
"""Fast compression: the index is read far more often than it is written."""

_PARALLEL_SAVE_MIN_CHUNKS = 512
"""Below this size the process start-up costs more than the overlap saves."""


def _gzip_bytes(data: bytes) -> bytes:
    """Compress ``data`` with a fixed timestamp so bytes are deterministic."""
    buffer = io.BytesIO()
    with gzip.GzipFile(
        fileobj=buffer,
        mode="wb",
        compresslevel=_GZIP_LEVEL,
        mtime=0,
    ) as handle:
        handle.write(data)
    return buffer.getvalue()


def _canonical_json(value: object) -> bytes:
    """Serialise ``value`` as compact, sorted, UTF-8 JSON bytes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        # Index payloads are trees, never self-referential. Skipping the
        # cycle check measurably speeds up the multi-megabyte BM25 artifact.
        check_circular=False,
    ).encode("utf-8")


def _bm25_payload(index: BM25Index) -> dict[str, object]:
    """Return the canonical BM25 state without copying the postings.

    :meth:`BM25Index.to_dict` builds a fresh list for every posting and sorts
    every mapping, which costs several seconds on a full corpus. Canonical JSON
    already sorts keys and serialises tuples as arrays, so the internal
    structures can be encoded directly.
    """
    return {
        "k1": index.k1,
        "b": index.b,
        "n_chunks": index.n_chunks,
        "avgdl": index.avgdl,
        "doc_lengths": index.doc_lengths,
        "df": index.df,
        "idf_scores": index.idf_scores,
        "postings": index.postings,
    }


def _chunk_to_dict(chunk: Chunk) -> dict[str, object]:
    """Serialise one chunk without losing its exact span or metadata."""
    return {
        "file_path": chunk.file_path,
        "first": chunk.first,
        "last": chunk.last,
        "text": chunk.text,
        "lang": chunk.lang,
        "symbol": chunk.symbol,
        "breadcrumb": chunk.breadcrumb,
        "tf": dict(sorted(chunk.tf.items())),
    }


def _chunk_from_dict(
    row: Mapping[str, object],
    *,
    max_chunk_size: int,
) -> Chunk:
    """Rebuild and validate a chunk stored by :func:`_chunk_to_dict`.

    Raises:
        ValueError: If a field is missing or invalid.
    """
    required = ("file_path", "first", "last", "text", "lang")
    missing = [field for field in required if field not in row]
    if missing:
        raise ValueError(
            "chunk is missing required fields: " + ", ".join(missing)
        )
    raw_tf = _as_mapping(row.get("tf", {}), "tf")
    frequencies: dict[str, int] = {}
    for term, count in raw_tf.items():
        if not isinstance(term, str) or not term:
            raise ValueError("tf keys must be non-empty strings.")
        frequencies[term] = _as_int(count, f"tf[{term!r}]")
    return Chunk(
        file_path=_as_str(row["file_path"], "file_path"),
        first=_as_int(row["first"], "first"),
        last=_as_int(row["last"], "last"),
        text=_as_str(row["text"], "text"),
        lang=_as_str(row["lang"], "lang"),
        symbol=_as_optional_str(row.get("symbol"), "symbol"),
        breadcrumb=_as_optional_str(row.get("breadcrumb"), "breadcrumb"),
        tf=frequencies,
        max_chunk_size=max_chunk_size,
    )


def _chunks_jsonl(chunks: Sequence[Chunk]) -> str:
    """Serialise every chunk as one JSON object per line."""
    return "".join(
        json.dumps(
            _chunk_to_dict(chunk),
            ensure_ascii=False,
            allow_nan=False,
            check_circular=False,
        )
        + "\n"
        for chunk in chunks
    )


def _write_chunks_file(path: Path, chunks: Sequence[Chunk]) -> None:
    """Write ``chunks.jsonl`` atomically."""
    atomic_write_text(path, _chunks_jsonl(chunks))


def _write_bm25_file(path: Path, bm25: BM25Index) -> None:
    """Write the compressed BM25 artifact atomically."""
    atomic_write_bytes(
        path,
        _gzip_bytes(_canonical_json(_bm25_payload(bm25))),
    )


def _write_artifacts(
    chunks_path: Path,
    bm25_path: Path,
    chunks: Sequence[Chunk],
    bm25: BM25Index,
) -> None:
    """Write both artifacts, overlapping them when the corpus is large.

    ``chunks.jsonl`` and ``bm25.json.gz`` are independent. On platforms with
    ``fork`` the chunk file is written by a child that inherits the chunks
    without pickling them, while the parent serialises the BM25 index. Small
    corpora and platforms without ``fork`` stay sequential.
    """
    methods = mp.get_all_start_methods()
    if len(chunks) < _PARALLEL_SAVE_MIN_CHUNKS or "fork" not in methods:
        _write_chunks_file(chunks_path, chunks)
        _write_bm25_file(bm25_path, bm25)
        return

    context = mp.get_context("fork")
    writer = context.Process(
        target=_write_chunks_file,
        args=(chunks_path, chunks),
    )
    writer.start()
    try:
        _write_bm25_file(bm25_path, bm25)
    except BaseException:
        writer.terminate()
        writer.join()
        raise
    writer.join()
    if writer.exitcode != 0:
        raise OSError(
            "Failed to write the chunk artifact; see the traceback above."
        )
