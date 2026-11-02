"""Deterministic corpus traversal.

Walks ``--corpus_dir`` with ``pathlib`` in sorted order, filters by an
allowlist of text extensions, skips binaries, images, virtual environments,
VCS metadata and cache directories, and yields the logical path (starting
with ``data/raw/vllm-0.10.1/``), the absolute path and the size.

The walker never reads the ground-truth datasets and never normalises the
logical prefix: retrieval must emit the path exactly as it was indexed.

Used by: ``src.indexing.indexer`` and ``tests.test_walker``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DEFAULT_TEXT_EXTENSIONS: frozenset[str] = frozenset({
    ".py",
    ".md",
    ".txt",
    ".rst",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".sh",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".cpp",
    ".cmake",
    ".jinja",
})
"""Extensions considered indexable text by the walker."""

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "build",
    "dist",
    ".idea",
    ".vscode",
})
"""Directory names skipped even when they contain allowed extensions."""


@dataclass(frozen=True)
class CorpusFile:
    """A corpus file ready to be read and chunked.

    Attributes:
        logical_path: Corpus-relative path, for example
            ``data/raw/vllm-0.10.1/vllm/entrypoints/llm.py``.
        absolute_path: Real path on disk, used to read the file.
        size: File size in bytes, taken from ``stat()``.
    """

    logical_path: str
    absolute_path: Path
    size: int

    def __post_init__(self) -> None:
        """Validate the path and size invariants.

        Raises:
            ValueError: If the logical path is empty, absolute, contains
                ``..`` or the size is negative.
        """
        if not self.logical_path:
            raise ValueError("logical_path cannot be empty.")
        logical = PurePosixPath(self.logical_path)
        if logical.is_absolute() or ".." in logical.parts:
            raise ValueError(
                "logical_path must be relative and cannot contain '..'."
            )
        if not self.absolute_path.is_absolute():
            raise ValueError("absolute_path must be an absolute path.")
        if self.size < 0:
            raise ValueError("size cannot be negative.")

    @property
    def suffix(self) -> str:
        """Return the lower-case extension, including the dot."""
        return self.absolute_path.suffix.lower()


class CorpusWalker:
    """Walk a corpus directory deterministically.

    Args:
        corpus_dir: Root directory to traverse.
        extensions: Extensions to keep. Accepts ``"py"`` or ``".py"``.
            Defaults to :data:`DEFAULT_TEXT_EXTENSIONS`.
        ignored_dirs: Directory names to skip. Defaults to
            :data:`DEFAULT_IGNORED_DIRS`.
        logical_prefix: Prefix used for ``logical_path``. When omitted, it
            is derived from ``corpus_dir`` relative to the current directory.

    Raises:
        FileNotFoundError: If ``corpus_dir`` does not exist.
        NotADirectoryError: If ``corpus_dir`` is not a directory.
        ValueError: If the extension list or the logical prefix is invalid.
    """

    def __init__(
        self,
        corpus_dir: str | Path,
        *,
        extensions: Iterable[str] | None = None,
        ignored_dirs: Iterable[str] | None = None,
        logical_prefix: str | None = None,
    ) -> None:
        root = Path(corpus_dir).expanduser()
        if not root.exists():
            raise FileNotFoundError(
                f"Corpus directory does not exist: '{root}'."
            )
        if not root.is_dir():
            raise NotADirectoryError(
                f"Corpus path is not a directory: '{root}'."
            )
        self._root = root.resolve()
        self._extensions = self._normalise_extensions(
            DEFAULT_TEXT_EXTENSIONS if extensions is None else extensions
        )
        self._ignored_dirs = frozenset(
            DEFAULT_IGNORED_DIRS if ignored_dirs is None else ignored_dirs
        )
        self._logical_prefix = self._resolve_logical_prefix(
            self._root,
            logical_prefix,
        )

    def walk(self) -> Iterator[CorpusFile]:
        """Yield indexable corpus files in deterministic order.

        Yields:
            One :class:`CorpusFile` per allowed, non-ignored regular file.

        Raises:
            ValueError: If the corpus contains no indexable files.
        """
        found = False
        paths = sorted(
            self._root.rglob("*"),
            key=lambda item: item.as_posix(),
        )
        for path in paths:
            if not self._is_indexable(path):
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            found = True
            yield CorpusFile(
                logical_path=self._logical_path(path),
                absolute_path=path,
                size=size,
            )
        if not found:
            raise ValueError(
                f"No indexable files found under '{self._root}'."
            )

    def __iter__(self) -> Iterator[CorpusFile]:
        """Return an iterator over the corpus files."""
        return self.walk()

    @staticmethod
    def _normalise_extensions(
        extensions: Iterable[str],
    ) -> frozenset[str]:
        """Normalise extensions to lower-case strings starting with a dot."""
        normalised: set[str] = set()
        for extension in extensions:
            value = extension.strip().lower()
            if not value:
                raise ValueError("Extensions cannot be empty.")
            if not value.startswith("."):
                value = f".{value}"
            normalised.add(value)
        if not normalised:
            raise ValueError("At least one extension is required.")
        return frozenset(normalised)

    @staticmethod
    def _resolve_logical_prefix(
        corpus_dir: Path,
        explicit: str | None,
    ) -> str:
        """Return the POSIX prefix used to build logical paths."""
        if explicit is not None:
            prefix = PurePosixPath(explicit)
        else:
            try:
                prefix = PurePosixPath(
                    corpus_dir.resolve().relative_to(Path.cwd().resolve())
                )
            except ValueError:
                prefix = PurePosixPath(corpus_dir.name)
        if (
            prefix.is_absolute()
            or ".." in prefix.parts
            or not prefix.parts
        ):
            raise ValueError(
                "logical_prefix must be relative and cannot contain '..'."
            )
        return prefix.as_posix()

    def _is_ignored(self, path: Path) -> bool:
        """Return whether any parent directory is in the ignore list."""
        relative = path.relative_to(self._root)
        return any(
            part in self._ignored_dirs
            for part in relative.parts[:-1]
        )

    def _is_indexable(self, path: Path) -> bool:
        """Return whether a path is a regular, allowed, non-ignored file."""
        return (
            path.is_file()
            and not self._is_ignored(path)
            and path.suffix.lower() in self._extensions
        )

    def _logical_path(self, path: Path) -> str:
        """Join the logical prefix with the path relative to the root."""
        relative = path.relative_to(self._root)
        return (
            PurePosixPath(self._logical_prefix) / relative.as_posix()
        ).as_posix()
