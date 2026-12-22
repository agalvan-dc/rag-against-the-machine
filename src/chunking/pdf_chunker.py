"""PDF extraction and chunking helpers.

Transforms PDF files into Markdown (or plain text) so they can be processed by
the same indexing pipeline as other text documents.

The module keeps PDF dependencies optional:
- ``pdfplumber`` is preferred (text + table extraction).
- ``pypdf`` is used as a fallback (text extraction only).

Tables are rendered as Markdown by default, with TSV/JSON fallbacks for
irregular or loss-prone cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.chunking.base import BaseChunker, Chunk, MAX_CHUNK_SIZE
from src.chunking.markdown_chunker import MarkdownChunker
from src.utils.io import atomic_write_text

DEFAULT_TABLE_MODE = "markdown"  # "markdown" | "tsv" | "json" | "skip"


@dataclass(frozen=True, slots=True)
class PdfTable:
    """A table extracted from a PDF page."""

    page_number: int
    rows: list[list[str | None]]
    bbox: tuple[float, float, float, float] | None = None
    caption: str = ""


@dataclass(frozen=True, slots=True)
class PdfPage:
    """Extracted content from one PDF page."""

    page_number: int
    text: str
    tables: list[PdfTable]
    width: float | None = None
    height: float | None = None


@dataclass(frozen=True, slots=True)
class PdfDocument:
    """Extracted PDF content ready to render/chunk."""

    path: str
    pages: list[PdfPage]
    metadata: dict[str, str]


def normalize_cell(value: object) -> str:
    """Normalize a PDF table cell into safe single-line text."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    # Keep cell content readable inside markdown/tsv rows.
    text = " ".join(line.strip() for line in text.split("\n") if line.strip())
    return text


def _is_header_row(row: Sequence[str]) -> bool:
    cells = [cell.strip() for cell in row if cell.strip()]
    if not cells:
        return False
    # Heuristic: short, mostly alphabetic/header-like labels.
    alpha = sum(1 for cell in cells if any(ch.isalpha() for ch in cell))
    numeric = sum(1 for cell in cells if any(ch.isdigit() for ch in cell))
    return alpha >= max(1, numeric)


def _pad_rows(rows: Sequence[Sequence[object]]) -> list[list[str]]:
    width = max((len(row) for row in rows), default=0)
    padded: list[list[str]] = []
    for row in rows:
        current = [normalize_cell(cell) for cell in row]
        if len(current) < width:
            current.extend([""] * (width - len(current)))
        padded.append(current)
    return padded


def table_to_markdown(table: PdfTable) -> str:
    """Render a table as Markdown.

    Uses the first non-empty row as header when it looks like a header.
    Otherwise generates generic column names.
    """
    rows = _pad_rows(table.rows)
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return ""

    if _is_header_row(rows[0]):
        header = rows[0]
        body = rows[1:]
    else:
        header = [f"col{i + 1}" for i in range(len(rows[0]))]
        body = rows

    def esc(cell: str) -> str:
        return cell.replace("|", "\\|").strip()

    header = [esc(cell) or f"col{i + 1}" for i, cell in enumerate(header)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in body:
        row = [esc(cell) for cell in row]
        if len(row) < len(header):
            row.extend([""] * (len(header) - len(row)))
        lines.append("| " + " | ".join(row[: len(header)]) + " |")

    title = f"**Table (page {table.page_number})**"
    if table.caption.strip():
        title = f"**Table (page {table.page_number}) — {table.caption.strip()}**"
    return "\n".join([title, "", *lines, ""])


def table_to_tsv(table: PdfTable) -> str:
    """Render a table as TSV inside a fenced code block."""
    rows = _pad_rows(table.rows)
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return ""
    lines = ["```tsv"]
    for row in rows:
        cleaned = [
            cell.replace("\t", " ").replace("\n", " ") for cell in row
        ]
        lines.append("\t".join(cleaned))
    lines.append("```")
    title = f"Table (page {table.page_number})"
    if table.caption.strip():
        title = f"{title}: {table.caption.strip()}"
    return "\n".join([title, "", *lines, ""])


def table_to_json_block(table: PdfTable) -> str:
    """Render a table as JSON for lossless debugging."""
    import json

    rows = _pad_rows(table.rows)
    payload = {
        "page": table.page_number,
        "caption": table.caption,
        "rows": rows,
    }
    return "\n".join([
        f"Table (page {table.page_number}) JSON",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "```",
        "",
    ])


def render_table(table: PdfTable, *, mode: str = DEFAULT_TABLE_MODE) -> str:
    """Render a table according to the selected mode."""
    mode = mode.lower().strip()
    if mode == "skip":
        return ""
    if mode == "markdown":
        rendered = table_to_markdown(table)
        # Fallback if markdown looks suspiciously wide/uneven.
        if rendered:
            return rendered
        return ""
    if mode == "tsv":
        return table_to_tsv(table)
    if mode == "json":
        return table_to_json_block(table)
    raise ValueError(f"Unsupported table mode: {mode!r}")


def _extract_with_pdfplumber(
    path: Path,
    *,
    table_mode: str,
    password: str | None,
) -> PdfDocument:
    import pdfplumber

    pages: list[PdfPage] = []
    metadata: dict[str, str] = {}
    with pdfplumber.open(str(path), password=password or "") as pdf:
        raw_meta = pdf.metadata or {}
        for key, value in raw_meta.items():
            if value is None:
                continue
            metadata[str(key)] = str(value)

        for index, page in enumerate(pdf.pages, start=1):
            try:
                filtered = page
                try:
                    # pdfplumber >=0.10 supports explicit table filtering.
                    # Keep a fallback for older versions.
                    if hasattr(page, "find_tables") and hasattr(page, "outside_bbox"):
                        tables_found = page.find_tables() or []
                        if tables_found:
                            bboxes = [
                                t.bbox for t in tables_found
                                if getattr(t, "bbox", None)
                            ]
                            for bbox in bboxes:
                                try:
                                    filtered = filtered.outside_bbox(bbox)
                                except Exception:
                                    filtered = page
                                    break
                except Exception:
                    filtered = page

                try:
                    text = filtered.extract_text() or ""
                except Exception:
                    text = page.extract_text() or ""

                tables: list[PdfTable] = []
                if table_mode != "skip":
                    try:
                        raw_tables = page.extract_tables() or []
                    except Exception:
                        raw_tables = []
                    for raw in raw_tables:
                        rows: list[list[str | None]] = [
                            [normalize_cell(cell) for cell in (row or [])]
                            for row in (raw or [])
                        ]
                        rows = [row for row in rows if any(cell for cell in row)]
                        if rows:
                            tables.append(PdfTable(page_number=index, rows=rows))

                pages.append(
                    PdfPage(
                        page_number=index,
                        text=text.strip(),
                        tables=tables,
                        width=(
                            float(page.width)
                            if getattr(page, "width", None) else None
                        ),
                        height=(
                            float(page.height)
                            if getattr(page, "height", None) else None
                        ),
                    )
                )
            except Exception:
                pages.append(PdfPage(page_number=index, text="", tables=[]))

    return PdfDocument(path=path.as_posix(), pages=pages, metadata=metadata)


def _extract_with_pypdf(
    path: Path,
    *,
    password: str | None,
) -> PdfDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path), password=password)
    metadata: dict[str, str] = {}
    raw_meta: dict[str, object] = dict(reader.metadata or {})
    for key, value in raw_meta.items():
        if value is None:
            continue
        metadata[str(key).lstrip("/")] = str(value)

    pages: list[PdfPage] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        pages.append(PdfPage(page_number=index, text=text, tables=[]))
    return PdfDocument(path=path.as_posix(), pages=pages, metadata=metadata)


def extract_pdf_document(
    path: str | Path,
    *,
    table_mode: str = DEFAULT_TABLE_MODE,
    password: str | None = None,
) -> PdfDocument:
    """Extract pages, text and tables from a PDF.

    Prefers ``pdfplumber`` for text+tables; falls back to ``pypdf`` for text.
    """
    pdf_path = Path(path).expanduser()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: '{pdf_path}'.")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got '{pdf_path.name}'.")

    try:
        return _extract_with_pdfplumber(
            pdf_path, table_mode=table_mode, password=password
        )
    except ModuleNotFoundError:
        pass
    except Exception:
        # Fall back to pypdf if pdfplumber fails on a specific document.
        try:
            return _extract_with_pypdf(pdf_path, password=password)
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "PDF extraction requires 'pdfplumber' (preferred) or 'pypdf'."
            ) from exc

    try:
        return _extract_with_pypdf(pdf_path, password=password)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PDF extraction requires 'pdfplumber' (preferred) or 'pypdf'."
        ) from exc


def pdf_to_plain_text(doc: PdfDocument, *, table_mode: str = DEFAULT_TABLE_MODE) -> str:
    """Render extracted PDF content to plain text."""
    lines: list[str] = [Path(doc.path).name, ""]
    for page in doc.pages:
        lines.append(f"Page {page.page_number}")
        lines.append("")
        if page.text.strip():
            lines.append(page.text.strip())
            lines.append("")
        for table in page.tables:
            rendered = render_table(table, mode=table_mode)
            if rendered:
                lines.append(rendered.strip())
                lines.append("")
    return "\n".join(lines).strip() + "\n"


def pdf_to_markdown(doc: PdfDocument, *, table_mode: str = DEFAULT_TABLE_MODE) -> str:
    """Render extracted PDF content to Markdown."""
    name = Path(doc.path).stem.replace("_", " ").replace("-", " ")
    title = doc.metadata.get("Title") or name
    parts: list[str] = [f"# {title}".strip(), ""]
    source = doc.path
    parts.append(f"_Source: {source}_")
    parts.append("")

    for page in doc.pages:
        parts.append(f"## Page {page.page_number}")
        parts.append("")
        if page.text.strip():
            parts.append(page.text.strip())
            parts.append("")
        for index, table in enumerate(page.tables, start=1):
            rendered = render_table(table, mode=table_mode)
            if not rendered:
                continue
            if not rendered.lstrip().startswith("**Table"):
                parts.append(f"**Table {index} (page {page.page_number})**")
                parts.append("")
            parts.append(rendered.strip())
            parts.append("")

    return "\n".join(parts).strip() + "\n"


def write_derived_markdown(
    doc: PdfDocument,
    *,
    output_path: str | Path,
    table_mode: str = DEFAULT_TABLE_MODE,
) -> Path:
    """Write rendered Markdown to disk and return its path."""
    target = Path(output_path).expanduser()
    atomic_write_text(target, pdf_to_markdown(doc, table_mode=table_mode))
    return target


class PdfChunker(BaseChunker):
    """Chunk PDF-derived Markdown/text into Chunk objects.

    It reuses :class:`MarkdownChunker` after extraction so PDF content follows
    the same chunking rules as normal documentation.
    """

    def __init__(
        self,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        *,
        table_mode: str = DEFAULT_TABLE_MODE,
    ) -> None:
        super().__init__(max_chunk_size)
        self.table_mode = table_mode
        self._markdown = MarkdownChunker(max_chunk_size)

    def chunk(self, text: str, *, file_path: str) -> list[Chunk]:
        """Chunk already-rendered PDF text/Markdown."""
        return self._markdown.chunk(text, file_path=file_path)

    def chunk_pdf(self, path: str | Path) -> list[Chunk]:
        """Extract a PDF, render to Markdown, then chunk it."""
        pdf_path = Path(path).expanduser()
        doc = extract_pdf_document(pdf_path, table_mode=self.table_mode)
        rendered = pdf_to_markdown(doc, table_mode=self.table_mode)
        return self.chunk(rendered, file_path=pdf_path.as_posix())


def pdf_file_to_markdown_path(
    pdf_path: str | Path,
    *,
    derived_root: str | Path,
    corpus_root: str | Path | None = None,
    table_mode: str = DEFAULT_TABLE_MODE,
) -> Path:
    """Convert one PDF to a derived Markdown file under ``derived_root``.

    The returned path can be indexed by the normal text/markdown pipeline.
    """
    source = Path(pdf_path).expanduser().resolve()
    derived_root_path = Path(derived_root).expanduser().resolve()
    derived_root_path.mkdir(parents=True, exist_ok=True)

    if corpus_root is not None:
        root = Path(corpus_root).expanduser().resolve()
        try:
            relative = source.relative_to(root)
        except ValueError:
            relative = Path(source.name)
    else:
        relative = Path(source.name)

    target = (derived_root_path / relative).with_suffix(".md")
    doc = extract_pdf_document(source, table_mode=table_mode)
    # Store a logical-ish source in metadata for traceability.
    if doc.path != source.as_posix():
        doc = PdfDocument(
            path=source.as_posix(),
            pages=doc.pages,
            metadata=doc.metadata,
        )
    return write_derived_markdown(doc, output_path=target, table_mode=table_mode)
