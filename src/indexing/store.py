"""Persistence and validation of the index.

Writes ``chunks.jsonl`` (one exact span per line), ``bm25.json.gz`` (a
deterministic gzip-compressed JSON posting index) and ``manifest.json`` (format
version, chunking/BM25 parameters, per-file SHA-256 hashes, artifact checksums,
corpus fingerprint and aggregate statistics).

The three files form one generation: they are written into a staging
directory, the manifest is written last, and the whole directory is swapped
into place with a backup so an interrupted run never leaves a half-written
index. Loading validates the version, artifact sizes, checksums, chunk count,
BM25 parameters and the corpus fingerprint, and raises actionable errors for
missing or corrupt indexes instead of tracebacks.

The fingerprint is computed from the per-file content hashes plus every
setting that changes the index output, never from ``created_at``. Reindexing
an unchanged corpus therefore keeps the same fingerprint, which makes it a
stable cache key and a safe incremental-indexing baseline.

Used by: ``src.indexing.indexer``, ``src.indexing.incremental``,
``src.indexing.inspection``, ``src.retrieval.retriever``, ``src.retrieval.cache``
and ``src.pipeline``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import uuid
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.chunking import MAX_CHUNK_SIZE, Chunk
from src.utils.io import (
    atomic_write_bytes,
    atomic_write_text,
    ensure_dir,
    read_json,
    read_jsonl,
)

from .lexical import BM25Index

FORMAT_VERSION = 1
"""Version of the on-disk layout. Increment when a stored field changes."""

CHUNKER_VERSION = 1
"""Version of the chunking strategies, mixed into the fingerprint."""

CHUNKS_FILE = "chunks.jsonl"
"""File holding one exact chunk span per line."""

BM25_FILE = "bm25.json.gz"
"""File holding the gzip-compressed BM25 index."""

MANIFEST_FILE = "manifest.json"
"""File describing the generation; written last and used as commit marker."""

_HEX_DIGITS = frozenset("0123456789abcdef")


def _as_mapping(value: object, field: str) -> Mapping[object, object]:
    """Validate that ``value`` is a mapping and return it."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping.")
    return value


def _as_int(value: object, field: str) -> int:
    """Validate that ``value`` is an integer, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer.")
    return value


def _as_float(value: object, field: str) -> float:
    """Validate that ``value`` is a finite real number, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite.")
    return number


def _as_str(value: object, field: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _as_optional_str(value: object, field: str) -> str | None:
    """Validate that ``value`` is ``None`` or a non-empty string."""
    if value is None:
        return None
    return _as_str(value, field)


def _as_sha256(value: object, field: str) -> str:
    """Validate that ``value`` is a lowercase SHA-256 hexadecimal digest."""
    digest = _as_str(value, field).lower()
    if len(digest) != 64 or any(char not in _HEX_DIGITS for char in digest):
        raise ValueError(
            f"{field} must be a 64-character hexadecimal SHA-256 digest."
        )
    return digest


def _as_string_map(value: object, field: str) -> dict[str, object]:
    """Validate that ``value`` is a mapping with non-empty string keys."""
    mapping = _as_mapping(value, field)
    result: dict[str, object] = {}
    for raw_key, item in mapping.items():
        key = _as_str(raw_key, f"{field} key")
        result[key] = item
    return result


def _as_file_map(value: object) -> dict[str, FileFingerprint]:
    """Validate and normalise the serialised per-file fingerprints."""
    mapping = _as_mapping(value, "files")
    files: dict[str, FileFingerprint] = {}
    for raw_path, raw_info in mapping.items():
        path = _as_str(raw_path, "files key")
        if isinstance(raw_info, FileFingerprint):
            files[path] = raw_info
        else:
            files[path] = FileFingerprint.from_dict(
                raw_info,
                f"files[{path!r}]",
            )
    return dict(sorted(files.items()))


def _as_artifact_map(value: object) -> dict[str, ArtifactInfo]:
    """Validate and normalise the serialised artifact checksums."""
    mapping = _as_mapping(value, "artifacts")
    artifacts: dict[str, ArtifactInfo] = {}
    for raw_name, raw_info in mapping.items():
        name = _as_str(raw_name, "artifacts key")
        if isinstance(raw_info, ArtifactInfo):
            artifacts[name] = raw_info
        else:
            artifacts[name] = ArtifactInfo.from_dict(
                raw_info,
                f"artifacts[{name!r}]",
            )
    return dict(sorted(artifacts.items()))


def _json_safe(value: object) -> Any:
    """Convert sets and nested mappings into deterministic JSON values."""
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_json_safe(item) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _gzip_bytes(data: bytes) -> bytes:
    """Compress ``data`` with a fixed timestamp so bytes are deterministic."""
    buffer = io.BytesIO()
    with gzip.GzipFile(
        fileobj=buffer,
        mode="wb",
        compresslevel=6,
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
    ).encode("utf-8")


def hash_file(path: str | Path, *, block_size: int = 1 << 20) -> str:
    """Return the lowercase SHA-256 digest of a file's bytes.

    Args:
        path: File to hash.
        block_size: Read size in bytes. The default keeps memory bounded for
            multi-megabyte index artifacts.

    Returns:
        The hexadecimal digest.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        IsADirectoryError: If ``path`` is a directory.
        OSError: For any other read error.
    """
    if block_size < 1:
        raise ValueError("block_size must be at least 1.")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def compute_fingerprint(
    files: Mapping[str, FileFingerprint | str],
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    chunker_version: int = CHUNKER_VERSION,
    k1: float = 1.5,
    b: float = 0.75,
    tokenizer_config: Mapping[str, object] | None = None,
) -> str:
    """Compute the corpus fingerprint that identifies an index generation.

    The digest covers the sorted per-file content hashes and every setting
    that can change the produced chunks or BM25 scores. It deliberately
    excludes timestamps and artifact checksums so two runs over the same
    corpus and configuration produce the same value, even when the files are
    written at different times.

    Args:
        files: Mapping of logical corpus path to :class:`FileFingerprint` or
            to a SHA-256 digest string.
        max_chunk_size: Configured maximum characters per chunk.
        chunker_version: Version of the chunking strategies.
        k1: BM25 term-frequency saturation parameter.
        b: BM25 length-normalisation parameter.
        tokenizer_config: JSON-friendly tokenizer settings. Sets are accepted
            and normalised so the result is deterministic.

    Returns:
        The lowercase SHA-256 fingerprint.

    Raises:
        ValueError: If a path or digest is invalid or a parameter is outside
            its valid range.
    """
    if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
        raise ValueError(
            f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
        )
    if chunker_version < 1:
        raise ValueError("chunker_version must be at least 1.")
    if not math.isfinite(k1) or k1 <= 0.0:
        raise ValueError("k1 must be finite and greater than 0.")
    if not math.isfinite(b) or not 0.0 <= b <= 1.0:
        raise ValueError("b must be finite and between 0 and 1.")

    content_hashes: dict[str, str] = {}
    for raw_path, raw_value in files.items():
        path = _as_str(raw_path, "files key")
        if isinstance(raw_value, FileFingerprint):
            digest = raw_value.sha256
        else:
            digest = _as_sha256(raw_value, f"files[{path!r}]")
        content_hashes[path] = digest

    payload = {
        "format_version": FORMAT_VERSION,
        "chunker_version": chunker_version,
        "max_chunk_size": max_chunk_size,
        "k1": float(k1),
        "b": float(b),
        "tokenizer": _json_safe(tokenizer_config or {}),
        "files": dict(sorted(content_hashes.items())),
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


@dataclass(frozen=True)
class FileFingerprint:
    """Content hash and size of one corpus file.

    Attributes:
        sha256: SHA-256 digest of the file bytes.
        size: File size in bytes at indexing time.
    """

    sha256: str
    size: int

    def __post_init__(self) -> None:
        """Validate the digest and size."""
        object.__setattr__(
            self,
            "sha256",
            _as_sha256(self.sha256, "sha256"),
        )
        size = _as_int(self.size, "size")
        if size < 0:
            raise ValueError("size must be non-negative.")
        object.__setattr__(self, "size", size)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return {"sha256": self.sha256, "size": self.size}

    @classmethod
    def from_dict(cls, value: object, field: str) -> FileFingerprint:
        """Restore a fingerprint from :meth:`to_dict` output.

        Raises:
            ValueError: If ``value`` is not a valid mapping.
        """
        mapping = _as_mapping(value, field)
        if "sha256" not in mapping or "size" not in mapping:
            raise ValueError(f"{field} must contain 'sha256' and 'size'.")
        return cls(
            sha256=_as_sha256(mapping["sha256"], f"{field}.sha256"),
            size=_as_int(mapping["size"], f"{field}.size"),
        )


def fingerprint_file(path: str | Path) -> FileFingerprint:
    """Return the content hash and size of one file.

    Args:
        path: File to fingerprint.

    Returns:
        A validated :class:`FileFingerprint`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        OSError: If the file cannot be read or stat'ed.
    """
    source = Path(path)
    size = source.stat().st_size
    return FileFingerprint(sha256=hash_file(source), size=size)


@dataclass(frozen=True)
class ArtifactInfo:
    """Size and checksum of one persisted index artifact.

    Attributes:
        sha256: SHA-256 digest of the artifact bytes.
        size: Artifact size in bytes.
    """

    sha256: str
    size: int

    def __post_init__(self) -> None:
        """Validate the digest and size."""
        object.__setattr__(
            self,
            "sha256",
            _as_sha256(self.sha256, "sha256"),
        )
        size = _as_int(self.size, "size")
        if size < 0:
            raise ValueError("size must be non-negative.")
        object.__setattr__(self, "size", size)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return {"sha256": self.sha256, "size": self.size}

    @classmethod
    def from_dict(cls, value: object, field: str) -> ArtifactInfo:
        """Restore an artifact description from :meth:`to_dict` output.

        Raises:
            ValueError: If ``value`` is not a valid mapping.
        """
        mapping = _as_mapping(value, field)
        if "sha256" not in mapping or "size" not in mapping:
            raise ValueError(f"{field} must contain 'sha256' and 'size'.")
        return cls(
            sha256=_as_sha256(mapping["sha256"], f"{field}.sha256"),
            size=_as_int(mapping["size"], f"{field}.size"),
        )


def _chunk_stats(chunks: Sequence[Chunk]) -> dict[str, object]:
    """Return aggregate statistics for the manifest."""
    lengths = [chunk.length for chunk in chunks]
    languages = Counter(chunk.lang for chunk in chunks)
    total = sum(lengths)
    return {
        "n_chunks": len(chunks),
        "n_characters": total,
        "min_chunk_length": min(lengths) if lengths else 0,
        "max_chunk_length": max(lengths) if lengths else 0,
        "mean_chunk_length": round(total / len(lengths), 3) if lengths else 0.0,
        "languages": dict(sorted(languages.items())),
    }


@dataclass(frozen=True)
class IndexManifest:
    """Metadata that describes and validates one index generation.

    Attributes:
        format_version: On-disk layout version.
        created_at: UTC timestamp of the build. Excluded from the fingerprint.
        fingerprint: Global corpus fingerprint.
        n_chunks: Number of stored chunks.
        n_files: Number of fingerprint corpus files.
        max_chunk_size: Chunking limit used for the build.
        chunker_version: Chunking strategies version used for the build.
        k1: BM25 term-frequency saturation parameter.
        b: BM25 length-normalisation parameter.
        tokenizer: JSON-friendly tokenizer configuration.
        files: Logical path to content hash and size.
        artifacts: Artifact file name to checksum and size.
        stats: Aggregate chunk statistics.
    """

    format_version: int
    created_at: str
    fingerprint: str
    n_chunks: int
    n_files: int
    max_chunk_size: int
    chunker_version: int
    k1: float
    b: float
    tokenizer: Mapping[str, object]
    files: Mapping[str, FileFingerprint]
    artifacts: Mapping[str, ArtifactInfo]
    stats: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate the manifest and every nested record."""
        version = _as_int(self.format_version, "format_version")
        if version < 1:
            raise ValueError("format_version must be at least 1.")
        created_at = _as_str(self.created_at, "created_at")
        fingerprint = _as_sha256(self.fingerprint, "fingerprint")
        n_chunks = _as_int(self.n_chunks, "n_chunks")
        if n_chunks < 0:
            raise ValueError("n_chunks must be non-negative.")
        n_files = _as_int(self.n_files, "n_files")
        if n_files < 0:
            raise ValueError("n_files must be non-negative.")
        max_chunk_size = _as_int(self.max_chunk_size, "max_chunk_size")
        if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
            )
        chunker_version = _as_int(self.chunker_version, "chunker_version")
        if chunker_version < 1:
            raise ValueError("chunker_version must be at least 1.")
        k1 = _as_float(self.k1, "k1")
        if k1 <= 0.0:
            raise ValueError("k1 must be greater than 0.")
        b = _as_float(self.b, "b")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1.")
        tokenizer = _as_string_map(self.tokenizer, "tokenizer")
        files = _as_file_map(self.files)
        artifacts = _as_artifact_map(self.artifacts)
        if n_files != len(files):
            raise ValueError(
                f"n_files is {n_files} but the manifest lists {len(files)} "
                "files."
            )
        for required in (CHUNKS_FILE, BM25_FILE):
            if required not in artifacts:
                raise ValueError(
                    f"manifest is missing the {required!r} artifact."
                )
        stats = _as_string_map(self.stats, "stats")

        object.__setattr__(self, "format_version", version)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "fingerprint", fingerprint)
        object.__setattr__(self, "n_chunks", n_chunks)
        object.__setattr__(self, "n_files", n_files)
        object.__setattr__(self, "max_chunk_size", max_chunk_size)
        object.__setattr__(self, "chunker_version", chunker_version)
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "tokenizer", tokenizer)
        object.__setattr__(self, "files", files)
        object.__setattr__(self, "artifacts", artifacts)
        object.__setattr__(self, "stats", stats)

    @classmethod
    def create(
        cls,
        *,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        files: Mapping[str, FileFingerprint],
        artifacts: Mapping[str, ArtifactInfo],
        max_chunk_size: int = MAX_CHUNK_SIZE,
        chunker_version: int = CHUNKER_VERSION,
        tokenizer_config: Mapping[str, object] | None = None,
        created_at: str | None = None,
    ) -> IndexManifest:
        """Build a validated manifest for a written generation.

        Args:
            chunks: Chunks that were written, in index order.
            bm25: BM25 index built from the same chunks.
            files: Per-file content fingerprints for the indexed corpus.
            artifacts: Checksums recorded after writing each artifact.
            max_chunk_size: Chunking limit used for the build.
            chunker_version: Chunking strategies version.
            tokenizer_config: JSON-friendly tokenizer settings.
            created_at: Explicit UTC timestamp, mainly for tests.

        Returns:
            A manifest whose fingerprint matches ``files`` and ``config``.

        Raises:
            ValueError: If the BM25 index and the chunk list disagree, or a
                parameter is invalid.
        """
        if bm25.n_chunks != len(chunks):
            raise ValueError(
                f"BM25 index has {bm25.n_chunks} chunks but {len(chunks)} "
                "were provided."
            )
        timestamp = created_at or datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        tokenizer = dict(tokenizer_config or {})
        fingerprint = compute_fingerprint(
            files,
            max_chunk_size=max_chunk_size,
            chunker_version=chunker_version,
            k1=bm25.k1,
            b=bm25.b,
            tokenizer_config=tokenizer,
        )
        return cls(
            format_version=FORMAT_VERSION,
            created_at=timestamp,
            fingerprint=fingerprint,
            n_chunks=len(chunks),
            n_files=len(files),
            max_chunk_size=max_chunk_size,
            chunker_version=chunker_version,
            k1=bm25.k1,
            b=bm25.b,
            tokenizer=tokenizer,
            files=files,
            artifacts=artifacts,
            stats=_chunk_stats(chunks),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a deterministic, JSON-friendly representation."""
        return {
            "format_version": self.format_version,
            "created_at": self.created_at,
            "fingerprint": self.fingerprint,
            "n_chunks": self.n_chunks,
            "n_files": self.n_files,
            "max_chunk_size": self.max_chunk_size,
            "chunker_version": self.chunker_version,
            "k1": self.k1,
            "b": self.b,
            "tokenizer": _json_safe(self.tokenizer),
            "files": {
                path: info.to_dict()
                for path, info in sorted(self.files.items())
            },
            "artifacts": {
                name: info.to_dict()
                for name, info in sorted(self.artifacts.items())
            },
            "stats": _json_safe(self.stats),
        }

    @classmethod
    def from_dict(cls, payload: object) -> IndexManifest:
        """Restore and validate a manifest from :meth:`to_dict` output.

        Args:
            payload: Decoded JSON object.

        Returns:
            A fully validated manifest.

        Raises:
            ValueError: If a field is missing or has the wrong type.
        """
        mapping = _as_mapping(payload, "manifest")
        required = (
            "format_version",
            "created_at",
            "fingerprint",
            "n_chunks",
            "n_files",
            "max_chunk_size",
            "chunker_version",
            "k1",
            "b",
            "tokenizer",
            "files",
            "artifacts",
            "stats",
        )
        missing = [field for field in required if field not in mapping]
        if missing:
            raise ValueError(
                "manifest is missing required fields: " + ", ".join(missing)
            )
        return cls(
            format_version=_as_int(
                mapping["format_version"],
                "format_version",
            ),
            created_at=_as_str(mapping["created_at"], "created_at"),
            fingerprint=_as_sha256(mapping["fingerprint"], "fingerprint"),
            n_chunks=_as_int(mapping["n_chunks"], "n_chunks"),
            n_files=_as_int(mapping["n_files"], "n_files"),
            max_chunk_size=_as_int(
                mapping["max_chunk_size"],
                "max_chunk_size",
            ),
            chunker_version=_as_int(
                mapping["chunker_version"],
                "chunker_version",
            ),
            k1=_as_float(mapping["k1"], "k1"),
            b=_as_float(mapping["b"], "b"),
            tokenizer=_as_string_map(mapping["tokenizer"], "tokenizer"),
            files=_as_file_map(mapping["files"]),
            artifacts=_as_artifact_map(mapping["artifacts"]),
            stats=_as_string_map(mapping["stats"], "stats"),
        )


@dataclass(frozen=True)
class LoadedIndex:
    """A validated index ready for retrieval.

    Attributes:
        chunks: Chunks in their stored index order.
        bm25: BM25 index built from the same chunks.
        manifest: Metadata and fingerprint of the generation.
    """

    chunks: tuple[Chunk, ...]
    bm25: BM25Index
    manifest: IndexManifest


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


class IndexStore:
    """Save and load one index generation under ``index_dir``.

    Args:
        index_dir: Directory that holds the three index artifacts.
    """

    def __init__(self, index_dir: str | Path) -> None:
        """Store the target directory without touching the filesystem."""
        self.index_dir = Path(index_dir).expanduser()

    @property
    def chunks_path(self) -> Path:
        """Return the path of ``chunks.jsonl``."""
        return self.index_dir / CHUNKS_FILE

    @property
    def bm25_path(self) -> Path:
        """Return the path of ``bm25.json.gz``."""
        return self.index_dir / BM25_FILE

    @property
    def manifest_path(self) -> Path:
        """Return the path of ``manifest.json``."""
        return self.index_dir / MANIFEST_FILE

    @property
    def has_index(self) -> bool:
        """Return whether a manifest exists at the target directory."""
        return self.manifest_path.is_file()

    def save(
        self,
        *,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        files: Mapping[str, FileFingerprint],
        max_chunk_size: int = MAX_CHUNK_SIZE,
        chunker_version: int = CHUNKER_VERSION,
        tokenizer_config: Mapping[str, object] | None = None,
        created_at: str | None = None,
    ) -> IndexManifest:
        """Write a complete generation atomically and return its manifest.

        The artifacts are written into a staging directory next to the target,
        the manifest is written last, and the directory is swapped into place
        with a backup. Any failure leaves the previous generation untouched.

        Args:
            chunks: Chunks in index order.
            bm25: BM25 index built from ``chunks``.
            files: Per-file content fingerprints.
            max_chunk_size: Chunking limit used for the build.
            chunker_version: Chunking strategies version.
            tokenizer_config: JSON-friendly tokenizer settings.
            created_at: Explicit UTC timestamp, mainly for tests.

        Returns:
            The manifest stored with the generation.

        Raises:
            ValueError: If the inputs are inconsistent or invalid.
            OSError: If the generation cannot be written or swapped.
        """
        target = self.index_dir
        ensure_dir(target.parent)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{target.name}.staging-",
                dir=target.parent,
            )
        )
        try:
            manifest = self._write_generation(
                staging,
                chunks=chunks,
                bm25=bm25,
                files=files,
                max_chunk_size=max_chunk_size,
                chunker_version=chunker_version,
                tokenizer_config=tokenizer_config,
                created_at=created_at,
            )
            self._replace_generation(staging, target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return manifest

    def load(self) -> LoadedIndex:
        """Load and validate the current generation.

        Returns:
            The validated chunks, BM25 index and manifest.

        Raises:
            FileNotFoundError: If the index or one of its artifacts is absent.
            ValueError: If the manifest, checksums, fingerprint, counts or
                BM25 parameters are inconsistent.
        """
        self._recover_missing_generation()
        manifest_path = self.manifest_path
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Index not found at '{self.index_dir}'. "
                "Run `make index` (or `python -m src index`) first."
            )

        try:
            payload = read_json(manifest_path)
        except ValueError as exc:
            raise ValueError(
                f"Index manifest '{manifest_path}' is not valid JSON. "
                "Rebuild the index with `make index`."
            ) from exc
        try:
            manifest = IndexManifest.from_dict(payload)
        except ValueError as exc:
            raise ValueError(
                f"Index manifest '{manifest_path}' is invalid: {exc} "
                "Rebuild the index with `make index`."
            ) from exc

        if manifest.format_version != FORMAT_VERSION:
            raise ValueError(
                f"Index format version {manifest.format_version} is not "
                f"supported (expected {FORMAT_VERSION}). "
                "Rebuild the index with `make index`."
            )

        self._verify_artifact(CHUNKS_FILE, manifest)
        self._verify_artifact(BM25_FILE, manifest)

        expected = compute_fingerprint(
            manifest.files,
            max_chunk_size=manifest.max_chunk_size,
            chunker_version=manifest.chunker_version,
            k1=manifest.k1,
            b=manifest.b,
            tokenizer_config=manifest.tokenizer,
        )
        if expected != manifest.fingerprint:
            raise ValueError(
                "Index fingerprint does not match its manifest; the manifest "
                "was edited or the build configuration changed. "
                "Rebuild the index with `make index`."
            )

        chunks = self._load_chunks(manifest)
        bm25 = self._load_bm25()
        if len(chunks) != manifest.n_chunks:
            raise ValueError(
                f"Index stores {len(chunks)} chunks but the manifest expects "
                f"{manifest.n_chunks}. The index is incomplete or corrupt; "
                "rebuild it with `make index`."
            )
        if bm25.n_chunks != manifest.n_chunks:
            raise ValueError(
                f"BM25 index has {bm25.n_chunks} chunks but the manifest "
                f"expects {manifest.n_chunks}. "
                "Rebuild the index with `make index`."
            )
        if bm25.k1 != manifest.k1 or bm25.b != manifest.b:
            raise ValueError(
                "BM25 parameters do not match the manifest. "
                "Rebuild the index with `make index`."
            )
        return LoadedIndex(chunks=tuple(chunks), bm25=bm25, manifest=manifest)

    def _write_generation(
        self,
        directory: Path,
        *,
        chunks: Sequence[Chunk],
        bm25: BM25Index,
        files: Mapping[str, FileFingerprint],
        max_chunk_size: int,
        chunker_version: int,
        tokenizer_config: Mapping[str, object] | None,
        created_at: str | None,
    ) -> IndexManifest:
        """Write the artifacts into ``directory`` and return the manifest."""
        chunks_path = directory / CHUNKS_FILE
        bm25_path = directory / BM25_FILE
        manifest_path = directory / MANIFEST_FILE

        atomic_write_text(
            chunks_path,
            "".join(
                json.dumps(
                    _chunk_to_dict(chunk),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
                for chunk in chunks
            ),
        )
        atomic_write_bytes(
            bm25_path,
            _gzip_bytes(_canonical_json(bm25.to_dict())),
        )

        artifacts = {
            CHUNKS_FILE: ArtifactInfo(
                sha256=hash_file(chunks_path),
                size=chunks_path.stat().st_size,
            ),
            BM25_FILE: ArtifactInfo(
                sha256=hash_file(bm25_path),
                size=bm25_path.stat().st_size,
            ),
        }
        manifest = IndexManifest.create(
            chunks=chunks,
            bm25=bm25,
            files=files,
            artifacts=artifacts,
            max_chunk_size=max_chunk_size,
            chunker_version=chunker_version,
            tokenizer_config=tokenizer_config,
            created_at=created_at,
        )
        atomic_write_text(
            manifest_path,
            json.dumps(
                manifest.to_dict(),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
                sort_keys=True,
            )
            + "\n",
        )
        return manifest

    def _replace_generation(self, staging: Path, target: Path) -> None:
        """Swap ``staging`` into ``target``, restoring the old index on error."""
        backup: Path | None = None
        if target.exists():
            backup = target.parent / (
                f".{target.name}.backup-{uuid.uuid4().hex}"
            )
            os.replace(target, backup)
        try:
            os.replace(staging, target)
        except BaseException:
            if backup is not None and not target.exists():
                os.replace(backup, target)
            raise
        else:
            if backup is not None:
                shutil.rmtree(backup, ignore_errors=True)

    def _recover_missing_generation(self) -> None:
        """Restore a backup left by a crash between the two directory renames."""
        target = self.index_dir
        if target.exists():
            return
        backups = sorted(
            (
                path
                for path in target.parent.glob(f".{target.name}.backup-*")
                if path.is_dir()
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for backup in backups:
            if target.exists():
                return
            os.replace(backup, target)
            return

    def _verify_artifact(
        self,
        name: str,
        manifest: IndexManifest,
    ) -> None:
        """Verify an artifact's presence, size and checksum."""
        info = manifest.artifacts.get(name)
        if info is None:
            raise ValueError(
                f"Index manifest does not describe '{name}'. "
                "Rebuild the index with `make index`."
            )
        path = self.index_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Index artifact '{path}' is missing. "
                "Rebuild the index with `make index`."
            )
        size = path.stat().st_size
        if size != info.size:
            raise ValueError(
                f"Index artifact '{path}' has {size} bytes but the manifest "
                f"expects {info.size}; it is truncated or corrupt. "
                "Rebuild the index with `make index`."
            )
        digest = hash_file(path)
        if digest != info.sha256:
            raise ValueError(
                f"Index artifact '{path}' failed its SHA-256 checksum; it is "
                "corrupt. Rebuild the index with `make index`."
            )

    def _load_chunks(self, manifest: IndexManifest) -> list[Chunk]:
        """Read and validate every chunk in ``chunks.jsonl``."""
        chunks: list[Chunk] = []
        for line_number, row in enumerate(
            read_jsonl(self.chunks_path),
            start=1,
        ):
            try:
                chunks.append(
                    _chunk_from_dict(
                        row,
                        max_chunk_size=manifest.max_chunk_size,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid chunk at line {line_number} of "
                    f"'{self.chunks_path}': {exc} "
                    "Rebuild the index with `make index`."
                ) from exc
        return chunks

    def _load_bm25(self) -> BM25Index:
        """Read, decompress and validate ``bm25.json.gz``."""
        path = self.bm25_path
        try:
            raw = gzip.decompress(path.read_bytes())
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(
                f"Index artifact '{path}' is not a valid gzip file. "
                "Rebuild the index with `make index`."
            ) from exc
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Index artifact '{path}' does not contain valid JSON. "
                "Rebuild the index with `make index`."
            ) from exc
        try:
            return BM25Index.from_dict(payload)
        except ValueError as exc:
            raise ValueError(
                f"Invalid BM25 index in '{path}': {exc} "
                "Rebuild the index with `make index`."
            ) from exc
