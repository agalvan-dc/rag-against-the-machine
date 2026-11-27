"""Tests for index persistence and validation.

The corpus is deliberately tiny and synthetic, so every stored span, path,
checksum, fingerprint and BM25 parameter can be checked exactly. The tests
never touch the real ``data/`` tree.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from src.chunking import Chunk
from src.indexing import (
    BM25_FILE,
    CHUNKS_FILE,
    FORMAT_VERSION,
    MANIFEST_FILE,
    BM25Index,
    FileFingerprint,
    IndexManifest,
    IndexStore,
    Tokenizer,
    compute_fingerprint,
    fingerprint_file,
    hash_file,
)
from src.indexing.artifacts import _gzip_bytes
from src.utils.io import ensure_dir

PYTHON_TEXT = (
    'def greet(name: str) -> str:\n'
    '    """Return a greeting."""\n'
    '    return f"Hello, {name}!"\n'
)
MARKDOWN_TEXT = (
    "# Configuration\n"
    "\n"
    "The server reads YAML configuration from disk.\n"
    "\n"
    "Use fp8 for faster inference.\n"
)
PLAIN_TEXT = "Tensors and adapters are described in this note.\n"

PATHS = (
    "data/raw/vllm-0.10.1/vllm/greet.py",
    "data/raw/vllm-0.10.1/docs/configuration.md",
    "data/raw/vllm-0.10.1/notes/adapter.txt",
)
"""Logical corpus paths, preserved verbatim in every stored chunk."""

TEXTS = (PYTHON_TEXT, MARKDOWN_TEXT, PLAIN_TEXT)


def make_chunks() -> list[Chunk]:
    """Build four exact chunks covering the three synthetic files."""
    split = MARKDOWN_TEXT.index("Use fp8")
    return [
        Chunk.from_span(
            PYTHON_TEXT,
            file_path=PATHS[0],
            first=0,
            last=len(PYTHON_TEXT),
            lang="python",
            symbol="greet",
        ),
        Chunk.from_span(
            MARKDOWN_TEXT,
            file_path=PATHS[1],
            first=0,
            last=split,
            lang="markdown",
            breadcrumb="Configuration",
        ),
        Chunk.from_span(
            MARKDOWN_TEXT,
            file_path=PATHS[1],
            first=split,
            last=len(MARKDOWN_TEXT),
            lang="markdown",
            breadcrumb="Configuration",
        ),
        Chunk.from_span(
            PLAIN_TEXT,
            file_path=PATHS[2],
            first=0,
            last=len(PLAIN_TEXT),
            lang="text",
            tf={"adapters": 1, "tensors": 1},
        ),
    ]


def write_corpus(tmp_path: Path) -> dict[str, FileFingerprint]:
    """Write the synthetic corpus and return its per-file fingerprints."""
    corpus = tmp_path / "corpus"
    ensure_dir(corpus)
    files: dict[str, FileFingerprint] = {}
    for index, (path, text) in enumerate(zip(PATHS, TEXTS)):
        source = corpus / f"file-{index}.txt"
        source.write_text(text, encoding="utf-8")
        files[path] = fingerprint_file(source)
    return files


def save_index(
    tmp_path: Path,
    *,
    created_at: str = "2026-11-03T12:00:00+00:00",
) -> tuple[
    IndexStore,
    list[Chunk],
    BM25Index,
    dict[str, FileFingerprint],
    IndexManifest,
]:
    """Save the synthetic generation and return everything it was built from."""
    chunks = make_chunks()
    tokenizer = Tokenizer()
    bm25 = BM25Index.from_chunks(chunks, tokenizer)
    files = write_corpus(tmp_path)
    store = IndexStore(tmp_path / "index")
    manifest = store.save(
        chunks=chunks,
        bm25=bm25,
        files=files,
        tokenizer_config=tokenizer.config(),
        created_at=created_at,
    )
    return store, chunks, bm25, files, manifest


def read_manifest(store: IndexStore) -> dict[str, object]:
    """Return the mutable decoded manifest payload."""
    payload = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def write_manifest(store: IndexStore, payload: dict[str, object]) -> None:
    """Rewrite the manifest without touching the artifacts."""
    store.manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def sync_artifacts(store: IndexStore) -> None:
    """Update manifest checksums after deliberately tampering with a file."""
    payload = read_manifest(store)
    artifacts = payload["artifacts"]
    assert isinstance(artifacts, dict)
    for name in (CHUNKS_FILE, BM25_FILE):
        path = store.index_dir / name
        artifacts[name] = {
            "sha256": hash_file(path),
            "size": path.stat().st_size,
        }
    write_manifest(store, payload)


def test_save_creates_the_expected_layout(tmp_path: Path) -> None:
    """A generation contains exactly the three promised artifacts."""
    store, chunks, _, _, manifest = save_index(tmp_path)

    names = sorted(path.name for path in store.index_dir.iterdir())
    assert names == sorted([CHUNKS_FILE, BM25_FILE, MANIFEST_FILE])
    assert store.has_index
    assert len(store.chunks_path.read_text(encoding="utf-8").splitlines()) == (
        len(chunks)
    )
    with gzip.open(store.bm25_path, "rb") as handle:
        bm25_payload = json.loads(handle.read().decode("utf-8"))
    assert bm25_payload["k1"] == manifest.k1
    assert bm25_payload["b"] == manifest.b

    leftovers = [
        path.name
        for path in tmp_path.iterdir()
        if path.name.startswith(".index.")
    ]
    assert leftovers == []


def test_save_load_round_trip_preserves_chunks(tmp_path: Path) -> None:
    """Paths, spans, text, metadata and term frequencies survive verbatim."""
    store, chunks, _, _, manifest = save_index(tmp_path)

    loaded = store.load()

    assert loaded.manifest == manifest
    assert len(loaded.chunks) == len(chunks)
    for stored, restored in zip(chunks, loaded.chunks):
        assert restored.file_path == stored.file_path
        assert restored.first == stored.first
        assert restored.last == stored.last
        assert restored.text == stored.text
        assert restored.lang == stored.lang
        assert restored.symbol == stored.symbol
        assert restored.breadcrumb == stored.breadcrumb
        assert restored.length == stored.length
        assert restored.chunk_id == stored.chunk_id
        assert dict(restored.tf) == dict(stored.tf)


def test_save_load_round_trip_preserves_bm25(tmp_path: Path) -> None:
    """The restored BM25 index produces identical postings and scores."""
    store, _, bm25, _, _ = save_index(tmp_path)

    loaded = store.load()

    assert loaded.bm25.to_dict() == bm25.to_dict()
    query = ["configuration", "greet", "tensors"]
    assert loaded.bm25.search(query, k=3) == bm25.search(query, k=3)


def test_manifest_preserves_per_file_hashes_and_sizes(tmp_path: Path) -> None:
    """Each corpus file keeps its SHA-256 digest and byte size."""
    store, _, _, files, _ = save_index(tmp_path)

    loaded = store.load()

    assert loaded.manifest.files == files
    assert loaded.manifest.n_files == len(files)
    for path, info in files.items():
        assert loaded.manifest.files[path].sha256 == info.sha256
        assert loaded.manifest.files[path].size == info.size


def test_manifest_statistics_are_derived_from_chunks(tmp_path: Path) -> None:
    """The manifest reports coherent aggregate statistics."""
    store, chunks, _, _, _ = save_index(tmp_path)

    manifest = store.load().manifest

    assert manifest.stats["n_chunks"] == len(chunks)
    assert manifest.stats["n_characters"] == sum(c.length for c in chunks)
    assert manifest.stats["max_chunk_length"] == max(c.length for c in chunks)
    assert manifest.stats["languages"] == {
        "markdown": 2,
        "python": 1,
        "text": 1,
    }


def test_repeated_saves_are_deterministic(tmp_path: Path) -> None:
    """Identical inputs produce identical fingerprints and artifact bytes."""
    store, chunks, bm25, files, first = save_index(
        tmp_path,
        created_at="2026-11-03T12:00:00+00:00",
    )
    tokenizer = Tokenizer()
    second = store.save(
        chunks=chunks,
        bm25=bm25,
        files=files,
        tokenizer_config=tokenizer.config(),
        created_at="2026-11-04T08:30:00+00:00",
    )

    assert second.fingerprint == first.fingerprint
    assert second.artifacts == first.artifacts
    assert second.created_at != first.created_at


def test_fingerprint_is_stable_and_order_independent(tmp_path: Path) -> None:
    """Reordering the file mapping does not change the fingerprint."""
    files = write_corpus(tmp_path)
    reversed_files = dict(reversed(list(files.items())))
    tokenizer = Tokenizer()

    first = compute_fingerprint(
        files,
        tokenizer_config=tokenizer.config(),
    )
    second = compute_fingerprint(
        reversed_files,
        tokenizer_config=tokenizer.config(),
    )
    third = compute_fingerprint(
        files,
        tokenizer_config=dict(reversed(list(tokenizer.config().items()))),
    )

    assert first == second == third
    assert len(first) == 64


def test_fingerprint_changes_with_content_and_configuration(
    tmp_path: Path,
) -> None:
    """Any input that can change the index changes the fingerprint."""
    files = write_corpus(tmp_path)
    base = compute_fingerprint(files, tokenizer_config=Tokenizer().config())

    changed_files = dict(files)
    changed_files[PATHS[0]] = FileFingerprint(
        sha256=hashlib.sha256(b"different").hexdigest(),
        size=9,
    )
    assert compute_fingerprint(
        changed_files,
        tokenizer_config=Tokenizer().config(),
    ) != base
    assert compute_fingerprint(
        files,
        max_chunk_size=1500,
        tokenizer_config=Tokenizer().config(),
    ) != base
    assert compute_fingerprint(
        files,
        chunker_version=2,
        tokenizer_config=Tokenizer().config(),
    ) != base
    assert compute_fingerprint(
        files,
        k1=1.2,
        tokenizer_config=Tokenizer().config(),
    ) != base
    assert compute_fingerprint(
        files,
        b=0.5,
        tokenizer_config=Tokenizer().config(),
    ) != base
    assert compute_fingerprint(
        files,
        tokenizer_config=Tokenizer(use_stemming=True).config(),
    ) != base


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chunk_size": 0},
        {"chunker_version": 0},
        {"k1": 0.0},
        {"b": 1.5},
    ],
)
def test_compute_fingerprint_rejects_invalid_configuration(
    tmp_path: Path,
    kwargs: dict[str, int | float],
) -> None:
    """Invalid build parameters are rejected before anything is written."""
    files = write_corpus(tmp_path)
    max_chunk_size = kwargs.get("max_chunk_size", 2000)
    chunker_version = kwargs.get("chunker_version", 1)
    k1 = kwargs.get("k1", 1.5)
    b = kwargs.get("b", 0.75)
    with pytest.raises(ValueError):
        compute_fingerprint(
            files,
            max_chunk_size=int(max_chunk_size),
            chunker_version=int(chunker_version),
            k1=float(k1),
            b=float(b),
        )


def test_compute_fingerprint_rejects_invalid_file_digest() -> None:
    """A malformed per-file digest is rejected."""
    with pytest.raises(ValueError, match="SHA-256"):
        compute_fingerprint({"a.py": "not-a-digest"})


def test_empty_index_round_trips(tmp_path: Path) -> None:
    """An empty corpus produces a valid, loadable index."""
    store = IndexStore(tmp_path / "index")

    manifest = store.save(
        chunks=[],
        bm25=BM25Index(),
        files={},
        tokenizer_config=Tokenizer().config(),
    )
    loaded = store.load()

    assert manifest.n_chunks == 0
    assert manifest.n_files == 0
    assert loaded.chunks == ()
    assert loaded.bm25.n_chunks == 0
    assert loaded.manifest.stats == {
        "n_chunks": 0,
        "n_characters": 0,
        "min_chunk_length": 0,
        "max_chunk_length": 0,
        "mean_chunk_length": 0.0,
        "languages": {},
    }


def test_missing_index_raises_actionable_error(tmp_path: Path) -> None:
    """A missing index tells the user how to build it."""
    store = IndexStore(tmp_path / "missing")
    assert not store.has_index

    with pytest.raises(FileNotFoundError, match="Index not found"):
        store.load()
    with pytest.raises(FileNotFoundError, match="make index"):
        store.load()


def test_corrupt_manifest_raises_actionable_error(tmp_path: Path) -> None:
    """Invalid JSON in the manifest is reported without a traceback."""
    store, _, _, _, _ = save_index(tmp_path)
    store.manifest_path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        store.load()
    with pytest.raises(ValueError, match="make index"):
        store.load()


def test_manifest_missing_field_raises_actionable_error(
    tmp_path: Path,
) -> None:
    """A manifest without required fields is rejected clearly."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = read_manifest(store)
    payload.pop("fingerprint")
    write_manifest(store, payload)

    with pytest.raises(ValueError, match="missing required fields"):
        store.load()


def test_manifest_with_inconsistent_n_files_is_rejected(
    tmp_path: Path,
) -> None:
    """``n_files`` must equal the number of stored file fingerprints."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = read_manifest(store)
    payload["n_files"] = 99
    write_manifest(store, payload)

    with pytest.raises(ValueError, match="n_files"):
        store.load()


def test_unsupported_format_version_is_rejected(tmp_path: Path) -> None:
    """An index written by a newer format cannot be loaded silently."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = read_manifest(store)
    payload["format_version"] = FORMAT_VERSION + 1
    write_manifest(store, payload)

    with pytest.raises(ValueError, match="not supported"):
        store.load()


def test_fingerprint_mismatch_is_detected(tmp_path: Path) -> None:
    """Editing the fingerprint makes the generation self-inconsistent."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = read_manifest(store)
    payload["fingerprint"] = "0" * 64
    write_manifest(store, payload)

    with pytest.raises(ValueError, match="fingerprint does not match"):
        store.load()


def test_wrong_chunk_count_is_detected(tmp_path: Path) -> None:
    """A chunk count that disagrees with the stored rows is rejected."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = read_manifest(store)
    n_chunks = payload["n_chunks"]
    assert isinstance(n_chunks, int)
    payload["n_chunks"] = n_chunks + 1
    write_manifest(store, payload)

    with pytest.raises(ValueError, match="chunks but the manifest"):
        store.load()


def test_truncated_artifact_is_detected(tmp_path: Path) -> None:
    """A short artifact is reported before it can corrupt retrieval."""
    store, _, _, _, _ = save_index(tmp_path)
    with store.chunks_path.open("ab") as handle:
        handle.write(b"x")

    with pytest.raises(ValueError, match="truncated or corrupt"):
        store.load()


def test_artifact_checksum_mismatch_is_detected(tmp_path: Path) -> None:
    """Same-size tampering is caught by the SHA-256 checksum."""
    store, _, _, _, _ = save_index(tmp_path)
    data = bytearray(store.chunks_path.read_bytes())
    data[-2] = data[-2] ^ 0x01
    store.chunks_path.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="SHA-256 checksum"):
        store.load()


def test_missing_artifact_is_detected(tmp_path: Path) -> None:
    """A manifest without its BM25 file points at the missing path."""
    store, _, _, _, _ = save_index(tmp_path)
    store.bm25_path.unlink()

    with pytest.raises(FileNotFoundError, match="bm25.json.gz"):
        store.load()


def test_invalid_gzip_artifact_is_detected(tmp_path: Path) -> None:
    """A file that is not gzip is rejected after its checksum matches."""
    store, _, _, _, _ = save_index(tmp_path)
    size = store.bm25_path.stat().st_size
    store.bm25_path.write_bytes(b"x" * size)
    sync_artifacts(store)

    with pytest.raises(ValueError, match="not a valid gzip"):
        store.load()


def test_invalid_bm25_payload_is_detected(tmp_path: Path) -> None:
    """A valid gzip with an inconsistent BM25 payload is rejected."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = json.loads(gzip.decompress(store.bm25_path.read_bytes()))
    payload["doc_lengths"] = payload["doc_lengths"][:-1]
    store.bm25_path.write_bytes(_gzip_bytes(json.dumps(payload).encode()))
    sync_artifacts(store)

    with pytest.raises(ValueError, match="Invalid BM25 index"):
        store.load()


def test_bm25_parameter_mismatch_is_detected(tmp_path: Path) -> None:
    """BM25 parameters must match the manifest that describes them."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = json.loads(gzip.decompress(store.bm25_path.read_bytes()))
    payload["k1"] = 2.0
    store.bm25_path.write_bytes(_gzip_bytes(json.dumps(payload).encode()))
    sync_artifacts(store)

    with pytest.raises(ValueError, match="parameters do not match"):
        store.load()


def test_failure_before_swap_keeps_previous_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write failure leaves the previous index loadable."""
    store, _, _, files, first = save_index(tmp_path)
    new_chunks = make_chunks()
    new_bm25 = BM25Index.from_chunks(new_chunks, Tokenizer())

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(store, "_write_generation", explode)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        store.save(
            chunks=new_chunks,
            bm25=new_bm25,
            files=files,
            tokenizer_config=Tokenizer().config(),
        )

    assert store.load().manifest.fingerprint == first.fingerprint
    assert [
        path.name
        for path in tmp_path.iterdir()
        if path.name.startswith(".index.")
    ] == []


def test_failure_during_swap_restores_the_previous_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed directory rename restores the backup instead of losing it."""
    store, _, _, files, first = save_index(tmp_path)
    new_chunks = make_chunks()
    new_bm25 = BM25Index.from_chunks(new_chunks, Tokenizer())
    real_replace = os.replace

    def flaky_replace(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            destination_path == store.index_dir
            and source_path.name.startswith(f".{store.index_dir.name}.staging-")
        ):
            raise OSError("simulated swap failure")
        real_replace(source_path, destination_path)

    monkeypatch.setattr("src.indexing.store.os.replace", flaky_replace)
    with pytest.raises(OSError, match="simulated swap failure"):
        store.save(
            chunks=new_chunks,
            bm25=new_bm25,
            files=files,
            tokenizer_config=Tokenizer().config(),
        )

    assert store.load().manifest.fingerprint == first.fingerprint
    assert not list(
        tmp_path.glob(f".{store.index_dir.name}.backup-*")
    )


def test_load_recovers_a_backup_after_a_crash(tmp_path: Path) -> None:
    """A backup left between the two renames is restored transparently."""
    store, _, _, _, manifest = save_index(tmp_path)
    backup = tmp_path / f".{store.index_dir.name}.backup-deadbeef"
    os.replace(store.index_dir, backup)
    assert not store.index_dir.exists()

    loaded = store.load()

    assert store.has_index
    assert loaded.manifest.fingerprint == manifest.fingerprint
    assert not backup.exists()


def test_hash_file_and_fingerprint_file(tmp_path: Path) -> None:
    """File hashing matches hashlib and detects content changes."""
    source = tmp_path / "sample.bin"
    data = b"index me\x00twice"
    source.write_bytes(data)

    assert hash_file(source) == hashlib.sha256(data).hexdigest()
    first = fingerprint_file(source)
    assert first.sha256 == hashlib.sha256(data).hexdigest()
    assert first.size == len(data)

    source.write_bytes(data + b"!")
    second = fingerprint_file(source)
    assert second.sha256 != first.sha256
    assert second.size == len(data) + 1


def test_hash_file_rejects_invalid_block_size(tmp_path: Path) -> None:
    """A zero block size would loop forever, so it is rejected."""
    source = tmp_path / "sample.bin"
    source.write_bytes(b"data")
    with pytest.raises(ValueError, match="block_size"):
        hash_file(source, block_size=0)


def test_fingerprint_file_requires_an_existing_file(tmp_path: Path) -> None:
    """Fingerprinting a missing file keeps the standard error."""
    with pytest.raises(FileNotFoundError):
        fingerprint_file(tmp_path / "missing.bin")


def test_manifest_requires_both_mandatory_artifacts(tmp_path: Path) -> None:
    """A manifest without the BM25 artifact cannot describe a generation."""
    store, _, _, _, _ = save_index(tmp_path)
    payload = read_manifest(store)
    artifacts = payload["artifacts"]
    assert isinstance(artifacts, dict)
    artifacts.pop(BM25_FILE)
    write_manifest(store, payload)

    with pytest.raises(ValueError, match=BM25_FILE):
        store.load()


def test_manifest_from_dict_round_trips(tmp_path: Path) -> None:
    """``from_dict`` and ``to_dict`` are inverse operations."""
    store, _, _, _, manifest = save_index(tmp_path)

    restored = IndexManifest.from_dict(manifest.to_dict())

    assert restored == manifest
    assert restored.to_dict() == manifest.to_dict()
    assert restored.fingerprint == manifest.fingerprint
