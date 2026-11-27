"""Manifest, per-file fingerprints and corpus fingerprint.

A generation is described by an :class:`IndexManifest`: the format version,
the build parameters, the SHA-256 and size of every corpus file, the checksums
of the artifacts and aggregate statistics. The fingerprint is a SHA-256 over
the sorted file hashes plus every setting that changes chunks or scores. It
excludes ``created_at``, so reindexing an unchanged corpus keeps the same
value and the fingerprint can be used as a cache key or as the baseline for
incremental indexing.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.chunking import MAX_CHUNK_SIZE, Chunk

from .artifacts import _canonical_json
from .constants import (
    BM25_FILE,
    CHUNKER_VERSION,
    CHUNKS_FILE,
    FORMAT_VERSION,
)
from .hashing import hash_file
from .lexical import BM25Index
from .validation import (
    _as_float,
    _as_int,
    _as_mapping,
    _as_sha256,
    _as_str,
    _as_string_map,
    _json_safe,
)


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
