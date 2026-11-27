"""Indexing orchestration.

Walks the corpus, selects the Python, Markdown or generic chunker, tokenises
every chunk, builds the BM25 index and persists everything through
``src.indexing.store``. The heavy work is delegated to ``prepare_corpus`` so
chunking, tokenisation, term counting and file fingerprints happen in one
parallel pass.

The indexer never prints the final summary: it returns an :class:`IndexResult`
and the CLI decides how to present it. Progress is optional so tests and
batch jobs stay quiet.

Used by: the ``index`` CLI command and ``tests.test_indexer``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from src.chunking import MAX_CHUNK_SIZE
from src.indexing.corpus import prepare_corpus
from src.indexing.lexical import BM25Index
from src.indexing.manifest import IndexManifest
from src.indexing.store import IndexStore
from src.indexing.tokenizer import Tokenizer

__all__ = ["IndexResult", "Indexer"]


@dataclass(frozen=True)
class IndexResult:
    """Summary of a freshly built index generation.

    Attributes:
        index_dir: Directory where the generation was written.
        n_files: Number of fingerprinted corpus files.
        n_chunks: Number of stored chunks.
        n_terms: Number of distinct terms in the BM25 vocabulary.
        n_tokens: Sum of all chunk lengths, in tokens.
        elapsed_seconds: Wall-clock time of the whole pipeline.
        manifest: Complete manifest of the generation.
    """

    index_dir: Path
    n_files: int
    n_chunks: int
    n_terms: int
    n_tokens: int
    elapsed_seconds: float
    manifest: IndexManifest

    @property
    def fingerprint(self) -> str:
        """Return the stable corpus fingerprint of this generation."""
        return self.manifest.fingerprint


class Indexer:
    """Build and persist one index generation.

    Args:
        corpus_dir: Root directory of the corpus.
        index_dir: Destination directory of the generation.
        max_chunk_size: Maximum characters per chunk, from 1 to 2000.
        workers: Processes used by ``prepare_corpus``. ``None`` lets the
            corpus size decide; ``1`` forces sequential processing.
        tokenizer: Tokenizer to use. A default one is created when omitted.
        k1: BM25 term-frequency saturation parameter. Must be finite and
            positive.
        b: BM25 length-normalisation parameter, between 0 and 1.

    Raises:
        ValueError: If any parameter is outside its valid range.
    """

    def __init__(
        self,
        corpus_dir: str | Path,
        index_dir: str | Path,
        *,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        workers: int | None = None,
        tokenizer: Tokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
            )
        if workers is not None and workers < 1:
            raise ValueError("workers must be at least 1.")
        if not math.isfinite(k1) or k1 <= 0.0:
            raise ValueError("k1 must be finite and greater than 0.")
        if not math.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must be finite and between 0 and 1.")

        self.corpus_dir = Path(corpus_dir).expanduser()
        self.index_dir = Path(index_dir).expanduser()
        self.max_chunk_size = max_chunk_size
        self.workers = workers
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        self.k1 = k1
        self.b = b

    def index(self, *, progress: bool = True) -> IndexResult:
        """Build, persist and describe one complete index generation.

        Args:
            progress: Show a three-phase tqdm bar when ``True``. Tests and
                batch jobs can disable it.

        Returns:
            An :class:`IndexResult` with counts, elapsed time and manifest.

        Raises:
            FileNotFoundError: If the corpus does not exist.
            NotADirectoryError: If ``corpus_dir`` is not a directory.
            ValueError: If the corpus has no indexable files or the
                configuration is invalid.
            OSError: If the generation cannot be written.
        """
        started = time.perf_counter()
        with tqdm(
            total=3,
            desc="index",
            unit="phase",
            disable=not progress,
        ) as bar:
            prepared = prepare_corpus(
                self.corpus_dir,
                self.tokenizer,
                max_chunk_size=self.max_chunk_size,
                workers=self.workers,
            )
            bar.update()

            bm25 = BM25Index(k1=self.k1, b=self.b)
            bm25.build_from_counts(prepared.term_counts)
            bar.update()

            manifest = IndexStore(self.index_dir).save(
                chunks=prepared.chunks,
                bm25=bm25,
                files=prepared.files,
                max_chunk_size=self.max_chunk_size,
                tokenizer_config=self.tokenizer.config(),
            )
            bar.update()

        return IndexResult(
            index_dir=self.index_dir,
            n_files=manifest.n_files,
            n_chunks=manifest.n_chunks,
            n_terms=len(bm25.postings),
            n_tokens=sum(bm25.doc_lengths),
            elapsed_seconds=time.perf_counter() - started,
            manifest=manifest,
        )
