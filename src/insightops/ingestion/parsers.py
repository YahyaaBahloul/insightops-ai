"""Two-tier document parsing protocol: fast native extractors and lazy Docling adapter."""

import asyncio
import importlib
import mimetypes
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

import docx
import pdfplumber
import pymupdf
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from insightops.core.errors import ResourceValidationError, ServiceUnavailableError
from insightops.domain.ingestion import ParserTier
from insightops.ingestion.tabular import compute_file_sha256

BeforeParseHook = Callable[[], Awaitable[None]]


def _normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    cleaned = " ".join(str(value).replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("|", "\\|")


def _render_markdown_table(
    raw_rows: Sequence[Sequence[Any]],
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...], str] | None:
    cleaned_rows = [[_normalize_cell(cell) for cell in row] for row in raw_rows]
    non_empty = [row for row in cleaned_rows if any(cell != "" for cell in row)]
    if not non_empty:
        return None
    width = max(len(row) for row in non_empty)
    padded = [tuple(row + [""] * (width - len(row))) for row in non_empty]
    headers = padded[0]
    body_rows = tuple(padded[1:])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in body_rows:
        lines.append("| " + " | ".join(row) + " |")
    return headers, body_rows, "\n".join(lines)


class ExtractedTable(BaseModel):
    """Structured table extracted from a document with exact full_text character offsets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(ge=1)
    table_index: int = Field(ge=0)
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    markdown: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if self.char_start >= self.char_end:
            raise ValueError("ExtractedTable requires char_start < char_end")
        if len(self.markdown) != self.char_end - self.char_start:
            raise ValueError("ExtractedTable markdown length must match char_end - char_start")
        return self


class ParsedPage(BaseModel):
    """Single page of parsed document text with exact full_text character offsets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(ge=1)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    tables: tuple[ExtractedTable, ...] = ()

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if self.char_end < self.char_start:
            raise ValueError("ParsedPage requires char_end >= char_start")
        if len(self.text) != self.char_end - self.char_start:
            raise ValueError("ParsedPage text length must match char_end - char_start")
        return self


class ParsedDocument(BaseModel):
    """Canonical parsed document guaranteeing exact character-offset invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_uri: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    mime_type: str = Field(min_length=1)
    content_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    parser_tier: ParserTier
    full_text: str
    pages: tuple[ParsedPage, ...]
    tables: tuple[ExtractedTable, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_offset_invariants(self) -> Self:
        for page in self.pages:
            if self.full_text[page.char_start : page.char_end] != page.text:
                raise ValueError(
                    f"Page {page.page_number} span [{page.char_start}:{page.char_end}] "
                    "does not match full_text"
                )
            for table in page.tables:
                if self.full_text[table.char_start : table.char_end] != table.markdown:
                    raise ValueError(
                        f"Table {table.table_index} on page {table.page_number} span "
                        f"[{table.char_start}:{table.char_end}] does not match full_text"
                    )
        for table in self.tables:
            if self.full_text[table.char_start : table.char_end] != table.markdown:
                raise ValueError(
                    f"Document table {table.table_index} span "
                    f"[{table.char_start}:{table.char_end}] does not match full_text"
                )
        return self


@runtime_checkable
class DocumentParser(Protocol):
    """Protocol implemented by both fast native parsers and the lazy deep-OCR adapter."""

    @property
    def tier(self) -> ParserTier:
        """Return the parser tier (`fast` or `deep`)."""
        ...

    @property
    def supported_extensions(self) -> frozenset[str]:
        """Return lowercase file extensions supported by this parser."""
        ...

    async def parse(self, path: Path) -> ParsedDocument:
        """Parse a file into a span-preserving ParsedDocument."""
        ...


def _validate_file_for_parser(path: Path, supported: frozenset[str]) -> tuple[Path, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ResourceValidationError(
            f"Document file does not exist: {resolved}",
            details={"path": str(resolved)},
        )
    suffix = resolved.suffix.lower()
    if suffix not in supported:
        raise ResourceValidationError(
            f"Unsupported document extension '{suffix}'; expected one of {sorted(supported)}.",
            details={"path": str(resolved), "suffix": suffix},
        )
    return resolved, compute_file_sha256(resolved)


class FastPdfParser:
    """Low-RAM PDF parser combining PyMuPDF text extraction and pdfplumber table extraction."""

    @property
    def tier(self) -> ParserTier:
        return ParserTier.FAST

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf"})

    async def parse(self, path: Path) -> ParsedDocument:
        """Extract page-level text, tables, and exact character offsets from a PDF."""
        resolved, content_hash = _validate_file_for_parser(path, self.supported_extensions)
        return await asyncio.to_thread(self._parse_sync, resolved, content_hash)

    def _parse_sync(self, resolved: Path, content_hash: str) -> ParsedDocument:
        buffer_parts: list[str] = []
        cursor = 0
        pages: list[ParsedPage] = []
        all_tables: list[ExtractedTable] = []

        with (
            pymupdf.open(str(resolved)) as fitz_doc,  # type: ignore[no-untyped-call]
            pdfplumber.open(str(resolved)) as plumber_doc,
        ):
            fitz_meta = dict(fitz_doc.metadata or {})
            page_count = len(fitz_doc)

            for page_idx in range(page_count):
                page_number = page_idx + 1
                raw_text = str(fitz_doc[page_idx].get_text("text"))
                normalized_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()

                raw_tables: list[list[list[str | None]]] = []
                if page_idx < len(plumber_doc.pages):
                    raw_tables = plumber_doc.pages[page_idx].extract_tables() or []

                if buffer_parts:
                    buffer_parts.append("\n\n")
                    cursor += 2

                page_start = cursor
                page_segments: list[str] = []
                page_tables: list[ExtractedTable] = []

                if normalized_text:
                    page_segments.append(normalized_text)
                    buffer_parts.append(normalized_text)
                    cursor += len(normalized_text)

                table_counter = 0
                for raw_table in raw_tables:
                    rendered = _render_markdown_table(raw_table)
                    if rendered is None:
                        continue
                    headers, body_rows, markdown = rendered
                    if page_segments:
                        page_segments.append("\n\n")
                        buffer_parts.append("\n\n")
                        cursor += 2
                    table_start = cursor
                    page_segments.append(markdown)
                    buffer_parts.append(markdown)
                    cursor += len(markdown)
                    extracted = ExtractedTable(
                        page_number=page_number,
                        table_index=table_counter,
                        headers=headers,
                        rows=body_rows,
                        markdown=markdown,
                        char_start=table_start,
                        char_end=cursor,
                    )
                    page_tables.append(extracted)
                    all_tables.append(extracted)
                    table_counter += 1

                page_text = "".join(page_segments)
                pages.append(
                    ParsedPage(
                        page_number=page_number,
                        text=page_text,
                        char_start=page_start,
                        char_end=cursor,
                        tables=tuple(page_tables),
                    )
                )

        full_text = "".join(buffer_parts)
        return ParsedDocument(
            source_uri=resolved.as_uri(),
            filename=resolved.name,
            mime_type="application/pdf",
            content_hash=content_hash,
            parser_tier=self.tier,
            full_text=full_text,
            pages=tuple(pages),
            tables=tuple(all_tables),
            metadata={"extractor": "pymupdf+pdfplumber", "pdf_metadata": fitz_meta},
        )


def _heading_prefix(style_name: str | None) -> str:
    if not style_name:
        return ""
    lowered = style_name.strip().lower()
    if lowered.startswith("heading"):
        parts = lowered.split()
        if len(parts) >= 2 and parts[1].isdigit():
            level = min(max(int(parts[1]), 1), 6)
            return "#" * level + " "
        return "# "
    if lowered == "title":
        return "# "
    return ""


def _paragraph_has_page_break(paragraph: DocxParagraph) -> bool:
    return any(br.get(qn("w:type")) == "page" for br in paragraph._element.iter(qn("w:br")))


class FastDocxParser:
    """Low-RAM DOCX parser preserving reading order, headings, tables, and exact offsets."""

    @property
    def tier(self) -> ParserTier:
        return ParserTier.FAST

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".docx"})

    async def parse(self, path: Path) -> ParsedDocument:
        """Extract structured text, markdown tables, and exact offsets from a DOCX file."""
        resolved, content_hash = _validate_file_for_parser(path, self.supported_extensions)
        return await asyncio.to_thread(self._parse_sync, resolved, content_hash)

    def _parse_sync(self, resolved: Path, content_hash: str) -> ParsedDocument:
        document = docx.Document(str(resolved))
        page_blocks: list[
            list[tuple[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...]] | None]]
        ] = [[]]

        for child in document.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = DocxParagraph(child, document)
                text = para.text.replace("\r\n", "\n").replace("\r", "\n").strip()
                if text:
                    style_name = para.style.name if para.style is not None else None
                    formatted = f"{_heading_prefix(style_name)}{text}"
                    page_blocks[-1].append((formatted, None))
                if _paragraph_has_page_break(para) and page_blocks[-1]:
                    page_blocks.append([])
            elif isinstance(child, CT_Tbl):
                table = DocxTable(child, document)
                raw_rows = [[cell.text for cell in row.cells] for row in table.rows]
                rendered = _render_markdown_table(raw_rows)
                if rendered is not None:
                    headers, body_rows, markdown = rendered
                    page_blocks[-1].append((markdown, (headers, body_rows)))

        if len(page_blocks) > 1 and not page_blocks[-1]:
            page_blocks.pop()

        buffer_parts: list[str] = []
        cursor = 0
        pages: list[ParsedPage] = []
        all_tables: list[ExtractedTable] = []

        for page_idx, blocks in enumerate(page_blocks):
            page_number = page_idx + 1
            if buffer_parts:
                buffer_parts.append("\n\n")
                cursor += 2
            page_start = cursor
            page_segments: list[str] = []
            page_tables: list[ExtractedTable] = []
            table_counter = 0

            for block_text, table_meta in blocks:
                if page_segments:
                    page_segments.append("\n\n")
                    buffer_parts.append("\n\n")
                    cursor += 2
                block_start = cursor
                page_segments.append(block_text)
                buffer_parts.append(block_text)
                cursor += len(block_text)
                if table_meta is not None:
                    headers, body_rows = table_meta
                    extracted = ExtractedTable(
                        page_number=page_number,
                        table_index=table_counter,
                        headers=headers,
                        rows=body_rows,
                        markdown=block_text,
                        char_start=block_start,
                        char_end=cursor,
                    )
                    page_tables.append(extracted)
                    all_tables.append(extracted)
                    table_counter += 1

            pages.append(
                ParsedPage(
                    page_number=page_number,
                    text="".join(page_segments),
                    char_start=page_start,
                    char_end=cursor,
                    tables=tuple(page_tables),
                )
            )

        full_text = "".join(buffer_parts)
        return ParsedDocument(
            source_uri=resolved.as_uri(),
            filename=resolved.name,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            content_hash=content_hash,
            parser_tier=self.tier,
            full_text=full_text,
            pages=tuple(pages),
            tables=tuple(all_tables),
            metadata={"extractor": "python-docx"},
        )


class FastDocumentParser:
    """Default fast-path parser dispatching PDF, DOCX, and plain-text/Markdown files."""

    def __init__(self) -> None:
        self._pdf = FastPdfParser()
        self._docx = FastDocxParser()

    @property
    def tier(self) -> ParserTier:
        return ParserTier.FAST

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf", ".docx", ".txt", ".md"})

    async def parse(self, path: Path) -> ParsedDocument:
        """Dispatch to the appropriate lightweight native parser."""
        resolved, content_hash = _validate_file_for_parser(path, self.supported_extensions)
        suffix = resolved.suffix.lower()
        if suffix == ".pdf":
            return await self._pdf.parse(resolved)
        if suffix == ".docx":
            return await self._docx.parse(resolved)

        raw = await asyncio.to_thread(resolved.read_text, encoding="utf-8")
        normalized = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
        mime_type = mimetypes.guess_type(resolved.name)[0] or "text/plain"
        page = ParsedPage(
            page_number=1,
            text=normalized,
            char_start=0,
            char_end=len(normalized),
        )
        return ParsedDocument(
            source_uri=resolved.as_uri(),
            filename=resolved.name,
            mime_type=mime_type,
            content_hash=content_hash,
            parser_tier=self.tier,
            full_text=normalized,
            pages=(page,),
            tables=(),
            metadata={"extractor": "plain-text"},
        )


class DoclingParser:
    """Lazy deep-layout parser adapter with pre-parse hook for Ollama memory flushing."""

    def __init__(
        self,
        *,
        before_parse_hook: BeforeParseHook | None = None,
        converter_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._before_parse_hook = before_parse_hook
        self._converter_factory = converter_factory

    @property
    def tier(self) -> ParserTier:
        return ParserTier.DEEP

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf", ".docx"})

    def _build_converter(self) -> Any:
        if self._converter_factory is not None:
            return self._converter_factory()
        try:
            module = importlib.import_module("docling.document_converter")
        except ImportError as exc:
            raise ServiceUnavailableError(
                "Docling deep-OCR parser is not installed. "
                "Install optional dependencies with `uv sync --extra deep-ocr`.",
                details={"extra": "deep-ocr"},
            ) from exc
        converter_cls = module.DocumentConverter
        return converter_cls()

    async def parse(self, path: Path) -> ParsedDocument:
        """Invoke before_parse_hook (e.g. Ollama flush), then lazily run Docling."""
        resolved, content_hash = _validate_file_for_parser(path, self.supported_extensions)
        if self._before_parse_hook is not None:
            await self._before_parse_hook()

        converter = self._build_converter()
        conversion_result = await asyncio.to_thread(converter.convert, str(resolved))
        doc_obj = conversion_result.document
        markdown_text = str(doc_obj.export_to_markdown()).replace("\r\n", "\n").strip()

        raw_pages: list[str]
        if hasattr(doc_obj, "export_to_markdown_pages") and callable(
            doc_obj.export_to_markdown_pages
        ):
            raw_pages = [
                str(page_md).replace("\r\n", "\n").strip()
                for page_md in doc_obj.export_to_markdown_pages()
            ]
        else:
            raw_pages = [markdown_text]

        buffer_parts: list[str] = []
        cursor = 0
        pages: list[ParsedPage] = []
        for idx, page_md in enumerate(raw_pages):
            if buffer_parts:
                buffer_parts.append("\n\n")
                cursor += 2
            start = cursor
            buffer_parts.append(page_md)
            cursor += len(page_md)
            pages.append(
                ParsedPage(
                    page_number=idx + 1,
                    text=page_md,
                    char_start=start,
                    char_end=cursor,
                )
            )

        full_text = "".join(buffer_parts)
        mime_type = (
            "application/pdf"
            if resolved.suffix.lower() == ".pdf"
            else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        return ParsedDocument(
            source_uri=resolved.as_uri(),
            filename=resolved.name,
            mime_type=mime_type,
            content_hash=content_hash,
            parser_tier=self.tier,
            full_text=full_text,
            pages=tuple(pages),
            tables=(),
            metadata={"extractor": "docling"},
        )
