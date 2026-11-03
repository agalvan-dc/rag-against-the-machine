"""Tests for deterministic corpus traversal."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexing.walker import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_TEXT_EXTENSIONS,
    CorpusFile,
    CorpusWalker,
)

PREFIX = "data/raw/vllm-0.10.1"


def _build_corpus(root: Path) -> Path:
    """Create a small corpus with allowed, ignored and binary files."""
    corpus = root / PREFIX
    (corpus / "pkg").mkdir(parents=True)
    (corpus / "pkg" / "main.py").write_text(
        "print('hello')\n",
        encoding="utf-8",
    )
    (corpus / "README.md").write_text("# Docs\n", encoding="utf-8")
    (corpus / "notes.txt").write_text("notes\n", encoding="utf-8")
    (corpus / "data.json").write_text("{}\n", encoding="utf-8")
    (corpus / "image.png").write_bytes(b"\x89PNG\r\n")
    (corpus / "binary.bin").write_bytes(b"\x00\x01\x02")

    (corpus / ".git" / "hooks").mkdir(parents=True)
    (corpus / ".git" / "hooks" / "pre-commit.py").write_text(
        "pass\n",
        encoding="utf-8",
    )
    (corpus / "__pycache__").mkdir()
    (corpus / "__pycache__" / "cached.py").write_text(
        "pass\n",
        encoding="utf-8",
    )
    (corpus / ".venv" / "lib").mkdir(parents=True)
    (corpus / ".venv" / "lib" / "vendor.py").write_text(
        "pass\n",
        encoding="utf-8",
    )
    (corpus / "node_modules").mkdir()
    (corpus / "node_modules" / "index.js").write_text(
        "console.log(1);\n",
        encoding="utf-8",
    )
    return corpus


def test_walk_yields_files_in_sorted_order(tmp_path: Path) -> None:
    """Logical paths are sorted and only allowed files are returned."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    files = list(walker.walk())
    paths = [item.logical_path for item in files]

    assert paths == sorted(paths)
    assert paths == [
        f"{PREFIX}/README.md",
        f"{PREFIX}/data.json",
        f"{PREFIX}/notes.txt",
        f"{PREFIX}/pkg/main.py",
    ]


def test_walk_is_deterministic(tmp_path: Path) -> None:
    """Two walks of the same corpus return the same sequence."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    assert list(walker.walk()) == list(walker.walk())


def test_walk_filters_binaries_and_images(tmp_path: Path) -> None:
    """Images and binaries never appear in the result."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    suffixes = {item.suffix for item in walker.walk()}

    assert suffixes <= DEFAULT_TEXT_EXTENSIONS
    assert ".png" not in suffixes
    assert ".bin" not in suffixes


def test_walk_skips_ignored_directories(tmp_path: Path) -> None:
    """VCS, cache, virtualenv and node_modules directories are skipped."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    paths = [item.logical_path for item in walker.walk()]

    for ignored in (".git", "__pycache__", ".venv", "node_modules"):
        assert all(ignored not in path for path in paths)


def test_logical_paths_keep_the_prefix(tmp_path: Path) -> None:
    """Every logical path starts with the requested prefix."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    for item in walker.walk():
        assert item.logical_path.startswith(f"{PREFIX}/")
        assert not item.logical_path.startswith("/")


def test_default_prefix_is_relative_to_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default prefix is derived from the corpus location."""
    corpus = _build_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    walker = CorpusWalker(corpus)

    paths = [item.logical_path for item in walker.walk()]

    assert paths
    assert all(path.startswith(f"{PREFIX}/") for path in paths)


def test_sizes_match_stat(tmp_path: Path) -> None:
    """Each reported size equals the real file size."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    for item in walker.walk():
        assert item.size == item.absolute_path.stat().st_size
        assert item.size >= 0


def test_custom_extensions_accept_values_without_dot(
    tmp_path: Path,
) -> None:
    """Extensions may be given as ``py`` or ``.py``."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(
        corpus,
        extensions=["PY", "md"],
        logical_prefix=PREFIX,
    )

    suffixes = {item.suffix for item in walker.walk()}

    assert suffixes == {".py", ".md"}


def test_walker_is_iterable(tmp_path: Path) -> None:
    """The walker can be used directly in a for loop."""
    corpus = _build_corpus(tmp_path)
    walker = CorpusWalker(corpus, logical_prefix=PREFIX)

    assert len(list(walker)) == 4


def test_missing_corpus_raises(tmp_path: Path) -> None:
    """A missing corpus directory raises a clear error."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        CorpusWalker(tmp_path / "missing")


def test_corpus_path_is_a_file_raises(tmp_path: Path) -> None:
    """A file cannot be used as a corpus directory."""
    path = tmp_path / "corpus.txt"
    path.write_text("not a directory\n", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="not a directory"):
        CorpusWalker(path)


def test_empty_corpus_raises(tmp_path: Path) -> None:
    """A corpus without indexable files raises a clear error."""
    walker = CorpusWalker(tmp_path, logical_prefix=PREFIX)

    with pytest.raises(ValueError, match="No indexable files"):
        list(walker.walk())


def test_corpus_with_only_binaries_raises(tmp_path: Path) -> None:
    """A corpus containing only binaries has no indexable files."""
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    walker = CorpusWalker(tmp_path, logical_prefix=PREFIX)

    with pytest.raises(ValueError, match="No indexable files"):
        list(walker.walk())


def test_empty_extensions_are_rejected(tmp_path: Path) -> None:
    """An empty extension list cannot define an indexable corpus."""
    with pytest.raises(ValueError, match="At least one extension"):
        CorpusWalker(tmp_path, extensions=[], logical_prefix=PREFIX)


def test_invalid_logical_prefix_is_rejected(tmp_path: Path) -> None:
    """Absolute prefixes and parent traversal are rejected."""
    with pytest.raises(ValueError, match="logical_prefix"):
        CorpusWalker(
            tmp_path,
            logical_prefix="/absolute/prefix",
        )
    with pytest.raises(ValueError, match="logical_prefix"):
        CorpusWalker(
            tmp_path,
            logical_prefix="../escape",
        )


def test_corpus_file_suffix_is_lower_case(tmp_path: Path) -> None:
    """The suffix helper normalises the extension."""
    path = tmp_path / "UPPER.PY"
    path.write_text("pass\n", encoding="utf-8")
    item = CorpusFile(
        logical_path="data/raw/vllm-0.10.1/UPPER.PY",
        absolute_path=path,
        size=5,
    )

    assert item.suffix == ".py"


def test_corpus_file_rejects_invalid_fields(tmp_path: Path) -> None:
    """Invalid logical paths, relative paths and sizes are rejected."""
    path = tmp_path / "file.py"
    path.write_text("pass\n", encoding="utf-8")

    with pytest.raises(ValueError, match="logical_path"):
        CorpusFile(logical_path="", absolute_path=path, size=5)
    with pytest.raises(ValueError, match="logical_path"):
        CorpusFile(
            logical_path="/absolute/file.py",
            absolute_path=path,
            size=5,
        )
    with pytest.raises(ValueError, match="logical_path"):
        CorpusFile(
            logical_path="../escape/file.py",
            absolute_path=path,
            size=5,
        )
    with pytest.raises(ValueError, match="absolute_path"):
        CorpusFile(
            logical_path="data/raw/vllm-0.10.1/file.py",
            absolute_path=Path("file.py"),
            size=5,
        )
    with pytest.raises(ValueError, match="size"):
        CorpusFile(
            logical_path="data/raw/vllm-0.10.1/file.py",
            absolute_path=path,
            size=-1,
        )


def _expected_indexable(corpus: Path) -> list[str]:
    """Reproduce the walker's allowlist independently of its implementation.

    The working copy may contain extra files that ``.gitignore`` keeps out of
    the repository (build artifacts, generated docs, editor caches). Comparing
    against a hard-coded count would turn those harmless files into failures,
    so the expectation is derived from the tree itself while the committed
    minimums below still detect a truncated corpus.
    """
    expected: list[str] = []
    for path in corpus.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in DEFAULT_TEXT_EXTENSIONS:
            continue
        if any(
            part in DEFAULT_IGNORED_DIRS
            for part in path.relative_to(corpus).parts[:-1]
        ):
            continue
        expected.append(
            f"{PREFIX}/{path.relative_to(corpus).as_posix()}"
        )
    return sorted(expected)


@pytest.mark.integration
def test_real_corpus_count_and_prefix() -> None:
    """The real corpus keeps its prefix and filters non-text files."""
    corpus = Path("data/raw/vllm-0.10.1")
    if not corpus.is_dir():
        pytest.skip("real corpus is not available")

    regular_files = sum(
        1 for path in corpus.rglob("*") if path.is_file()
    )
    expected = _expected_indexable(corpus)
    files = list(
        CorpusWalker(corpus, logical_prefix=PREFIX).walk()
    )

    # The committed corpus has 2585 files and 2489 indexable ones; a working
    # copy may legitimately contain extra ignored files, never fewer.
    assert regular_files >= 2585
    assert len(expected) >= 2489
    assert [item.logical_path for item in files] == expected
    assert all(
        item.logical_path.startswith(f"{PREFIX}/")
        for item in files
    )
    assert all(
        item.suffix.lower() in DEFAULT_TEXT_EXTENSIONS
        for item in files
    )
