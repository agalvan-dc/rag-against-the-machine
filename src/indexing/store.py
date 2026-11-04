"""Atomic persistence of one index generation.

An index generation is made of three artifacts under ``index_dir``:

* ``chunks.jsonl`` — one exact span and its metadata per line;
* ``bm25.json.gz`` — the canonical BM25 payload compressed with a fixed
  timestamp;
* ``manifest.json`` — versions, parameters, per-file SHA-256 hashes, artifact
  checksums, fingerprint and statistics.

The generation is written into a staging directory, the manifest is written
last as a commit marker, and the whole directory is swapped into place with a
recoverable backup. Loading validates the manifest, artifact sizes and
checksums, the fingerprint, the chunk counts and the BM25 parameters, raising
actionable errors for missing or corrupt indexes instead of tracebacks.

The smaller building blocks live next to this module:

* :mod:`src.indexing.manifest` — manifest, per-file fingerprints and hashes;
* :mod:`src.indexing.artifacts` — chunk rows, canonical JSON and gzip;
* :mod:`src.indexing.validation` — field validators;
* :mod:`src.indexing.hashing` — file SHA-256.

Used by: ``src.indexing.indexer``, ``src.indexing.incremental``,
``src.indexing.inspection``, ``src.retrieval.retriever``, ``src.retrieval.cache``
and ``src.pipeline``.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import uuid
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.chunking import MAX_CHUNK_SIZE, Chunk
from src.utils.io import (
    atomic_write_text,
    ensure_dir,
    read_json,
    read_jsonl,
)

from .artifacts import _chunk_from_dict, _write_artifacts
from .constants import (
    BM25_FILE,
    CHUNKER_VERSION,
    CHUNKS_FILE,
    FORMAT_VERSION,
    MANIFEST_FILE,
)
from .hashing import hash_file
from .lexical import BM25Index
from .manifest import (
    ArtifactInfo,
    FileFingerprint,
    IndexManifest,
    compute_fingerprint,
    fingerprint_file,
)

__all__ = [
    "BM25_FILE",
    "CHUNKER_VERSION",
    "CHUNKS_FILE",
    "FORMAT_VERSION",
    "MANIFEST_FILE",
    "ArtifactInfo",
    "FileFingerprint",
    "IndexManifest",
    "IndexStore",
    "LoadedIndex",
    "compute_fingerprint",
    "fingerprint_file",
    "hash_file",
]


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

        _write_artifacts(chunks_path, bm25_path, chunks, bm25)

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
