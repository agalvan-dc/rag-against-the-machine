"""Command-line interface.

Python Fire exposes one method per command. ``version``, ``inspect_chunks``,
``index``, ``stats``, ``show_chunk``, ``search``, ``search_dataset``,
``evaluate``, ``answer``, ``answer_dataset``, ``ingest_pdf`` and
``ingest_html`` are wired to the pipeline. ``serve`` remains for the API bonus
phase.

The CLI only validates the surface, delegates to the indexing/pipeline layer
and formats the result. It never writes index artifacts itself.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from src.chunking import MAX_CHUNK_SIZE
from src.chunking.html_chunker import HtmlChunker
from src.config import DEFAULT_CORPUS_DIR, DEFAULT_INDEX_DIR
from src.evaluation import (
    evaluate_retrieval,
    load_answered_dataset,
    load_student_results,
)
from src.generation.llm import QwenGenerator
from src.indexing.indexer import Indexer
from src.indexing.inspection import (
    build_preview_report,
    find_chunk,
    format_chunk_detail,
    format_stored_index_summary,
)
from src.indexing.store import IndexStore
from src.models import MinimalAnswer, MinimalSearchResults, StudentSearchResults
from src.pipeline import AnswerPipeline, SearchPipeline
from src.retrieval import Retriever


class RagCLI:
    """Fire entry point for the RAG pipeline."""

    def version(self) -> str:
        """Print the project version."""
        from src import __version__

        return f"rag-against-the-machine {__version__}"

    def index(
        self,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
        workers: int | None = None,
        k1: float = 1.5,
        b: float = 0.5,
    ) -> str:
        """Build the persisted index and return a readable summary.

        Args:
            max_chunk_size: Maximum characters per chunk, from 1 to 2000.
            corpus_dir: Root directory of the corpus.
            index_dir: Destination directory of the generation.
            workers: Processes used by ``prepare_corpus``. ``None`` lets the
                corpus size decide; ``1`` forces sequential processing.
            k1: BM25 term-frequency saturation parameter.
            b: BM25 length-normalisation parameter, between 0 and 1.

        Returns:
            A summary with file/chunk counts, vocabulary, token count,
            elapsed time and fingerprint.

        Raises:
            FileNotFoundError: If the corpus does not exist.
            ValueError: If the configuration or the corpus is invalid.
            OSError: If the index cannot be written.
        """
        result = Indexer(
            corpus_dir,
            index_dir,
            max_chunk_size=max_chunk_size,
            workers=workers,
        ).index()

        return (
            f"Indexed {result.n_chunks} chunks from {result.n_files} files "
            f"under {result.index_dir.as_posix()} in "
            f"{result.elapsed_seconds:.2f}s\n"
            f"  terms:       {result.n_terms}\n"
            f"  tokens:      {result.n_tokens}\n"
            f"  fingerprint: {result.fingerprint}"
        )

    def stats(self, index_dir: str = DEFAULT_INDEX_DIR) -> str:
        """Load the index and return its manifest and corpus statistics.

        Args:
            index_dir: Directory that contains the index generation.

        Returns:
            A report with fingerprint, build configuration, files, chunks,
            chunk lengths, languages, BM25 parameters and frequent terms.

        Raises:
            FileNotFoundError: If no index exists in ``index_dir``.
            ValueError: If the manifest or an artifact is invalid.
        """
        loaded = IndexStore(index_dir).load()
        return "\n".join([
            f"Index: {Path(index_dir).expanduser().as_posix()}",
            format_stored_index_summary(loaded),
        ])

    def search(
        self,
        query: str,
        k: int = 5,
        index_dir: str = DEFAULT_INDEX_DIR,
        json: bool = False,
    ) -> str:
        """Search the index and format sources for the user or the evaluator.

        Args:
            query: Raw user question.
            k: Maximum number of sources to retrieve.
            index_dir: Directory that contains the index generation.
            json: Emit a ``StudentSearchResults`` document instead of plain
                text. A fresh ``question_id`` is generated for the single
                question.

        Returns:
            One ``path [first:last]`` line per source, ``\"(no results)\"``
            when nothing matched, or indented JSON when ``json=True``.

        Raises:
            ValueError: If ``k`` is negative.
            FileNotFoundError: If no index exists in ``index_dir``.
        """
        sources = Retriever(index_dir).search(query, k)
        if json:
            results = StudentSearchResults(
                search_results=[
                    MinimalSearchResults(
                        question_id=str(uuid4()),
                        question=query,
                        retrieved_sources=sources,
                    )
                ],
                k=k,
            )
            return results.model_dump_json(indent=2)
        if not sources:
            return "(no results)"
        return "\n".join(
            f"{source.file_path} "
            f"[{source.first_character_index}:{source.last_character_index}]"
            for source in sources
        )

    def search_dataset(
        self,
        dataset_path: str,
        *,
        k: int = 5,
        save_directory: str,
        index_dir: str = DEFAULT_INDEX_DIR,
        progress: bool = True,
    ) -> str:
        """Search a whole dataset and write ``StudentSearchResults`` JSON.

        Args:
            dataset_path: JSON file with a ``rag_questions`` list.
            k: Maximum number of sources per question. Zero is valid.
            save_directory: Directory where the result JSON is written.
            index_dir: Directory that contains the index generation.
            progress: Render a tqdm bar while iterating the dataset.

        Returns:
            A line reporting the path of the saved result file.

        Raises:
            ValueError: If ``k`` is negative or the dataset is invalid.
            FileNotFoundError: If the dataset or the index is missing.
            OSError: If the result cannot be written.
        """
        output = SearchPipeline(
            index_dir,
            k=k,
            progress=progress,
        ).run(dataset_path, save_directory)
        return f"Saved student_search_results to {output.as_posix()}"

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        k: int | None = None,
    ) -> str:
        """Evaluate local retrieval quality against an answered dataset.

        Args:
            student_search_results_path: JSON produced by ``search_dataset``.
            dataset_path: Answered dataset JSON with ground-truth sources.
            k: Optional recall cutoff override. When omitted, use the ``k``
                stored in the student results.

        Returns:
            A human-readable recall@k report.

        Raises:
            ValueError: If either JSON is invalid, the dataset has no ground
                truth, question ids are missing, or ``k`` is invalid.
            FileNotFoundError: If an input file does not exist.
            OSError: If an input file cannot be read.
        """
        student = load_student_results(student_search_results_path)
        dataset = load_answered_dataset(dataset_path)
        report = evaluate_retrieval(student, dataset, k=k)
        return report.format_text()

    def answer(
        self,
        query: str,
        k: int = 5,
        index_dir: str = DEFAULT_INDEX_DIR,
        json_output: bool = False,
    ) -> str:
        """Retrieve sources and generate a grounded answer for one question.

        Args:
            query: Raw user question.
            k: Maximum number of sources to retrieve and pass to the model.
            index_dir: Directory that contains the index generation.
            json_output: Emit a JSON object instead of plain text.

        Returns:
            The generated answer (and optionally sources) as text or JSON.

        Raises:
            ValueError: If ``k`` is negative or the query is invalid.
            FileNotFoundError: If the index is missing.
            OSError: If the model or index cannot be read.
        """
        retriever = Retriever(index_dir)
        sources = retriever.search(query, k)
        generator = QwenGenerator()
        answer = generator.answer(query, sources, project_root=".")

        if json_output:
            payload = MinimalAnswer(
                question_id=str(uuid4()),
                question=query,
                retrieved_sources=sources,
                answer=answer,
            )
            return payload.model_dump_json(indent=2)

        lines = [answer, "", "Sources:"]
        if not sources:
            lines.append("- (none)")
        else:
            for source in sources:
                lines.append(
                    f"- {source.file_path} "
                    f"[{source.first_character_index}:{source.last_character_index}]"
                )
        return "\n".join(lines)

    def answer_dataset(
        self,
        student_search_results_path: str,
        *,
        save_directory: str,
        index_dir: str = DEFAULT_INDEX_DIR,
        progress: bool = True,
    ) -> str:
        """Generate answers for a batch of precomputed search results.

        Args:
            student_search_results_path: JSON produced by ``search_dataset``.
            save_directory: Directory where the answer JSON is written.
            index_dir: Directory that contains the index generation (used to
                re-read source spans from the corpus/index metadata).
            progress: Render a tqdm bar while iterating questions.

        Returns:
            A line reporting the path of the saved result file.

        Raises:
            ValueError: If the input JSON is invalid.
            FileNotFoundError: If the input or index is missing.
            OSError: If the result cannot be written.
        """
        output = AnswerPipeline(
            index_dir=index_dir,
            progress=progress,
            project_root=".",
        ).run(student_search_results_path, save_directory)
        return f"Saved student_search_results_and_answer to {output.as_posix()}"

    def ingest_pdf(
        self,
        source: str,
        derived_dir: str,
        *,
        corpus_root: str | None = None,
        table_mode: str = "markdown",
    ) -> str:
        """Convert PDF files into derived Markdown for normal indexing.

        Optional ingestion helper: it never runs during ``index`` and only
        needs ``pdfplumber``/``pypdf`` when actually called. Tables are
        rendered as Markdown by default (``tsv``/``json``/``skip`` also work).

        Args:
            source: A ``.pdf`` file or a directory containing PDF files.
            derived_dir: Directory where the derived ``.md`` files are written.
            corpus_root: Optional root used to preserve relative paths under
                ``derived_dir``.
            table_mode: One of ``markdown``, ``tsv``, ``json`` or ``skip``.

        Returns:
            A summary with the number of converted files and their paths.

        Raises:
            FileNotFoundError: If ``source`` does not exist.
            ValueError: If ``table_mode`` is invalid or no PDFs were found.
            OSError: If a derived file cannot be written.
        """
        from src.chunking.pdf_chunker import pdf_file_to_markdown_path

        if table_mode not in {"markdown", "tsv", "json", "skip"}:
            raise ValueError(
                "table_mode must be one of: markdown, tsv, json, skip."
            )
        root = Path(source).expanduser()
        if not root.exists():
            raise FileNotFoundError(f"PDF source does not exist: '{root}'.")
        if root.is_file() and root.suffix.lower() == ".pdf":
            pdfs = [root]
        elif root.is_dir():
            pdfs = sorted(
                path for path in root.rglob("*")
                if path.suffix.lower() == ".pdf"
            )
        else:
            pdfs = []
        if not pdfs:
            raise ValueError(f"No .pdf files found under '{root}'.")

        written = [
            pdf_file_to_markdown_path(
                pdf,
                derived_root=derived_dir,
                corpus_root=corpus_root,
                table_mode=table_mode,
            )
            for pdf in pdfs
        ]
        lines = [
            f"Converted {len(written)} PDF file(s) to Markdown under "
            f"{Path(derived_dir).expanduser().as_posix()}"
        ]
        lines.extend(f"  - {path.as_posix()}" for path in written[:20])
        if len(written) > 20:
            lines.append(f"  ... and {len(written) - 20} more")
        return "\n".join(lines)

    def ingest_html(
        self,
        source: str,
        derived_dir: str,
        *,
        corpus_root: str | None = None,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        chunks: bool = False,
    ) -> str:
        """Extract the main content of HTML files into derived Markdown.

        Optional ingestion helper using only the standard library. Boilerplate
        (nav, footer, scripts, styles, ads) is dropped; headings, paragraphs,
        lists and code blocks are preserved as Markdown-like text.

        Args:
            source: An ``.html``/``.htm`` file or a directory containing them.
            derived_dir: Directory where the derived ``.md`` files are written.
            corpus_root: Optional root used to preserve relative paths under
                ``derived_dir``.
            max_chunk_size: Chunk size used when ``chunks=True``.
            chunks: When ``True``, also report how many ``Chunk`` objects the
                extracted content produces.

        Returns:
            A summary with the number of converted files and their paths.

        Raises:
            FileNotFoundError: If ``source`` does not exist.
            ValueError: If no HTML files were found or ``max_chunk_size``
                is invalid.
            OSError: If a derived file cannot be written.
        """
        root = Path(source).expanduser()
        if not root.exists():
            raise FileNotFoundError(f"HTML source does not exist: '{root}'.")
        if root.is_file() and root.suffix.lower() in {".html", ".htm"}:
            html_files = [root]
        elif root.is_dir():
            html_files = sorted(
                path for path in root.rglob("*")
                if path.suffix.lower() in {".html", ".htm"}
            )
        else:
            html_files = []
        if not html_files:
            raise ValueError(f"No .html/.htm files found under '{root}'.")

        derived_root = Path(derived_dir).expanduser().resolve()
        base_root = (
            Path(corpus_root).expanduser().resolve()
            if corpus_root is not None else None
        )
        chunker = HtmlChunker(max_chunk_size)
        written: list[Path] = []
        total_chunks = 0
        for html_file in html_files:
            resolved = html_file.resolve()
            try:
                relative = (
                    resolved.relative_to(base_root)
                    if base_root is not None
                    else Path(resolved.name)
                )
            except ValueError:
                relative = Path(resolved.name)
            target = (derived_root / relative).with_suffix(".md")
            cleaned = HtmlChunker().write_clean_markdown(resolved, target)
            written.append(cleaned)
            if chunks:
                total_chunks += len(
                    chunker.chunk(
                        cleaned.read_text(encoding="utf-8", errors="replace"),
                        file_path=cleaned.as_posix(),
                    )
                )
        lines = [
            f"Converted {len(written)} HTML file(s) to Markdown under "
            f"{derived_root.as_posix()}"
        ]
        if chunks:
            lines.append(f"  chunks: {total_chunks}")
        lines.extend(f"  - {path.as_posix()}" for path in written[:20])
        if len(written) > 20:
            lines.append(f"  ... and {len(written) - 20} more")
        return "\n".join(lines)

    def show_chunk(
        self,
        chunk_id: str | None = None,
        path: str | None = None,
        offset: int | None = None,
        index_dir: str = DEFAULT_INDEX_DIR,
        raw: bool = False,
    ) -> str:
        """Return one stored chunk by identifier or by file and offset.

        Args:
            chunk_id: Stable ``chunk-...`` identifier.
            path: Exact logical corpus path stored in the index.
            offset: Character offset inside ``path``. When omitted, the first
                chunk of the file is returned.
            index_dir: Directory that contains the index generation.
            raw: Return only ``chunk.text`` when ``True``.

        Returns:
            The exact chunk text, optionally preceded by a metadata header.

        Raises:
            FileNotFoundError: If no index exists in ``index_dir``.
            ValueError: If the arguments are ambiguous, the chunk does not
                exist or the offset falls outside every chunk of the file.
        """
        loaded = IndexStore(index_dir).load()
        chunk = find_chunk(
            loaded.chunks,
            chunk_id=chunk_id,
            path=path,
            offset=offset,
        )
        return format_chunk_detail(chunk, raw=raw)

    def inspect_chunks(
        self,
        path: str,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        limit: int = 20,
        query: str | None = None,
        k: int = 5,
        max_files: int | None = None,
    ) -> str:
        """Print a visual report of the chunks produced for ``path``.

        Args:
            path: Corpus file or directory to inspect.
            max_chunk_size: Maximum characters per chunk, from 1 to 2000.
            limit: Maximum number of chunk rows displayed.
            query: Optional query used to show the in-memory BM25 ranking.
            k: Number of ranking results shown when ``query`` is provided.
            max_files: Optional directory file limit for quick previews.

        Returns:
            A plain-text report with spans, statistics and an optional
            BM25 ranking. Nothing is written to disk.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If ``max_chunk_size`` is outside ``1..2000``.
        """
        return build_preview_report(
            path,
            max_chunk_size=max_chunk_size,
            limit=limit,
            query=query,
            k=k,
            max_files=max_files,
        )

    def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        index_dir: str = DEFAULT_INDEX_DIR,
    ) -> None:
        """Start the optional local HTTP API (bonus 5)."""
        from src.api import serve as _serve

        _serve(host=host, port=port, index_dir=index_dir)
