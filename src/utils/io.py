"""File I/O helpers with consistent decoding and atomic writes.

Single place for reading corpus files (UTF-8 with ``errors="replace"``),
reading and writing JSON/JSONL, creating output directories and replacing
files atomically. Indexing and generation must decode bytes through the same
function so character offsets stay stable.

Used by: all chunkers, ``src.indexing.store``, ``src.pipeline``,
``src.generation.context`` and ``src.config``.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any


def read_text(path: str | Path) -> str:
    """Read a UTF-8 text file, replacing undecodable bytes.

    Newlines follow Python's default text mode, so ``\\r\\n`` becomes ``\\n``.
    Callers must use this function for both indexing and generation; otherwise
    character offsets can drift between the two stages.

    Args:
        path: File to read.

    Returns:
        The full decoded contents. An empty file returns ``""``.

    Raises:
        FileNotFoundError: If the file does not exist.
        PermissionError: If the file cannot be read.
        IsADirectoryError: If the path is a directory.
        OSError: For any other operating-system error.
    """
    with Path(path).open(
        mode="r",
        encoding="utf-8",
        errors="replace",
        newline=None,
    ) as handle:
        return handle.read()


def ensure_dir(path: str | Path) -> Path:
    """Create a directory and its parents if they do not exist.

    Args:
        path: Directory to create.

    Returns:
        The same path as a :class:`pathlib.Path`.

    Raises:
        FileExistsError: If the path exists and is not a directory.
        PermissionError: If the directory cannot be created.
        OSError: For any other operating-system error.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write text atomically, replacing the target only when complete.

    The content is written to a temporary file in the same directory, flushed
    to disk, and then moved over the target with :func:`os.replace`. A failure
    leaves any previous target untouched and removes the temporary file.

    Args:
        path: Destination file.
        text: Exact text to write. No newline is added automatically.

    Returns:
        The destination path as a :class:`pathlib.Path`.

    Raises:
        PermissionError: If the destination cannot be written.
        IsADirectoryError: If the destination is a directory.
        OSError: For any other operating-system error.
    """
    return _atomic_write(path, text, binary=False)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write bytes atomically, replacing the target only when complete.

    Uses the same temporary-file and :func:`os.replace` strategy as
    :func:`atomic_write_text`, which is required for compressed index files:
    a crash must never leave a truncated ``.gz`` that looks valid.

    Args:
        path: Destination file.
        data: Exact bytes to write.

    Returns:
        The destination path as a :class:`pathlib.Path`.

    Raises:
        PermissionError: If the destination cannot be written.
        IsADirectoryError: If the destination is a directory.
        OSError: For any other operating-system error.
    """
    return _atomic_write(path, data, binary=True)


def _atomic_write(
    path: str | Path,
    payload: str | bytes,
    *,
    binary: bool,
) -> Path:
    """Shared implementation for atomic text and binary writes."""
    target = Path(path)
    ensure_dir(target.parent)
    temporary: Path | None = None
    try:
        if binary:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(payload)  # type: ignore[arg-type]
                handle.flush()
                os.fsync(handle.fileno())
        else:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(payload)  # type: ignore[arg-type]
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return target


def read_json(path: str | Path) -> Any:
    """Read a JSON file using :func:`read_text`.

    Args:
        path: JSON file to read.

    Returns:
        The decoded Python object (usually a ``dict`` or a ``list``).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the contents are not valid JSON.
    """
    source = Path(path)
    try:
        return json.loads(read_text(source))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in '{source}' at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc


def write_json(path: str | Path, data: Any) -> Path:
    """Serialise an object to readable JSON and write it atomically.

    Args:
        path: Destination file.
        data: JSON-serialisable Python object.

    Returns:
        The destination path as a :class:`pathlib.Path`.

    Raises:
        TypeError: If ``data`` contains a non-serialisable value.
        ValueError: If ``data`` contains ``NaN`` or infinity.
        OSError: If the file cannot be written.
    """
    payload = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    return atomic_write_text(path, payload + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one JSON object per non-empty line of a JSONL file.

    Args:
        path: JSONL file to read.

    Yields:
        One dictionary per non-empty line, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a line is not valid JSON or is not a JSON object.
    """
    source = Path(path)
    with source.open(
        mode="r",
        encoding="utf-8",
        errors="replace",
        newline=None,
    ) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in '{source}' at line {line_number}: "
                    f"{exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object in '{source}' at line "
                    f"{line_number}."
                )
            yield value


def write_jsonl(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Serialise mappings as one JSON object per line, atomically.

    Args:
        path: Destination file.
        rows: Objects to write. Each one becomes one line.

    Returns:
        The destination path as a :class:`pathlib.Path`.

    Raises:
        TypeError: If a row contains a non-serialisable value.
        ValueError: If a row contains ``NaN`` or infinity.
        OSError: If the file cannot be written.
    """
    lines = [
        json.dumps(row, ensure_ascii=False, allow_nan=False)
        for row in rows
    ]
    payload = "\n".join(lines)
    if payload:
        payload += "\n"
    return atomic_write_text(path, payload)
