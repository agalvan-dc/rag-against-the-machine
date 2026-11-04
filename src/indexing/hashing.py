"""Content hashing used by the manifest and artifact checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path


def hash_file(path: str | Path, *, block_size: int = 1 << 20) -> str:
    """Return the lowercase SHA-256 digest of a file's bytes.

    Args:
        path: File to hash.
        block_size: Read size in bytes. The default keeps memory bounded for
            multi-megabyte index artifacts.

    Returns:
        The hexadecimal digest.

    Raises:
        ValueError: If ``block_size`` is smaller than ``1``.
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
