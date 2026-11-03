"""Tests for file reading, JSON helpers and atomic writes."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.io import (
    atomic_write_bytes,
    atomic_write_text,
    ensure_dir,
    read_json,
    read_jsonl,
    read_text,
    write_json,
    write_jsonl,
)


def test_read_text_decodes_utf8(tmp_path: Path) -> None:
    """Accented text is decoded without loss."""
    path = tmp_path / "sample.txt"
    path.write_text("línea con acentos\n", encoding="utf-8")
    assert read_text(path) == "línea con acentos\n"


def test_read_text_replaces_invalid_bytes(tmp_path: Path) -> None:
    """Invalid bytes become replacement characters instead of crashing."""
    path = tmp_path / "broken.txt"
    path.write_bytes(b"ok \xff\n")
    assert read_text(path) == "ok \ufffd\n"


def test_read_text_missing_file(tmp_path: Path) -> None:
    """A missing file raises the standard file error."""
    with pytest.raises(FileNotFoundError):
        read_text(tmp_path / "missing.txt")


def test_ensure_dir_creates_nested_directories(tmp_path: Path) -> None:
    """Nested directories are created and the call is idempotent."""
    target = tmp_path / "a" / "b" / "c"
    assert ensure_dir(target) == target
    assert target.is_dir()
    assert ensure_dir(target) == target


def test_ensure_dir_rejects_file(tmp_path: Path) -> None:
    """An existing file cannot be used as a directory."""
    target = tmp_path / "file.txt"
    target.write_text("content", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ensure_dir(target)


def test_atomic_write_text_creates_parents(tmp_path: Path) -> None:
    """The destination and missing parents are written exactly."""
    target = tmp_path / "nested" / "file.txt"
    assert atomic_write_text(target, "hello\n") == target
    assert target.read_text(encoding="utf-8") == "hello\n"


def test_atomic_write_text_keeps_previous_file_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed replacement leaves the old file and no temporary files."""
    target = tmp_path / "data.txt"
    target.write_text("old", encoding="utf-8")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("simulated failure")

    monkeypatch.setattr("src.utils.io.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated failure"):
        atomic_write_text(target, "new")

    assert target.read_text(encoding="utf-8") == "old"
    assert [path.name for path in tmp_path.iterdir()] == ["data.txt"]


def test_atomic_write_bytes_creates_parents(tmp_path: Path) -> None:
    """Binary content is written exactly, including NUL bytes."""
    target = tmp_path / "nested" / "artifact.bin"
    payload = b"\x1f\x8b\x00binary\xff"
    assert atomic_write_bytes(target, payload) == target
    assert target.read_bytes() == payload


def test_atomic_write_bytes_keeps_previous_file_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed binary replacement leaves the old file and no temporaries."""
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"old")

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("simulated binary failure")

    monkeypatch.setattr("src.utils.io.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated binary failure"):
        atomic_write_bytes(target, b"new")

    assert target.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["artifact.bin"]


def test_json_round_trip(tmp_path: Path) -> None:
    """JSON keeps accents and returns the same object."""
    path = tmp_path / "data.json"
    payload = {"nombre": "índice", "values": [1, 2, None]}
    assert write_json(path, payload) == path
    assert read_json(path) == payload
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_read_json_reports_invalid_content(tmp_path: Path) -> None:
    """Malformed JSON raises a ValueError with the file name."""
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json"):
        read_json(path)


def test_write_json_rejects_nan(tmp_path: Path) -> None:
    """NaN cannot produce valid JSON and is rejected."""
    with pytest.raises(ValueError):
        write_json(tmp_path / "nan.json", {"value": float("nan")})


def test_jsonl_round_trip(tmp_path: Path) -> None:
    """JSONL writes one object per line and reads them back in order."""
    path = tmp_path / "chunks.jsonl"
    rows = [{"id": "a", "text": "uno"}, {"id": "b", "text": "dos"}]
    assert write_jsonl(path, rows) == path
    assert list(read_jsonl(path)) == rows
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_jsonl_empty_file(tmp_path: Path) -> None:
    """An empty JSONL file produces no rows."""
    path = tmp_path / "empty.jsonl"
    write_jsonl(path, [])
    assert list(read_jsonl(path)) == []


def test_read_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    """Blank lines are ignored instead of producing empty objects."""
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert list(read_jsonl(path)) == [{"a": 1}, {"a": 2}]


def test_read_jsonl_rejects_non_object(tmp_path: Path) -> None:
    """Each line must be a JSON object, not a bare value."""
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        list(read_jsonl(path))


def test_read_jsonl_reports_line_number(tmp_path: Path) -> None:
    """An invalid line reports its one-based line number."""
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{bad}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        list(read_jsonl(path))
