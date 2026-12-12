"""Unit tests for two-tier document parsers, lazy Docling hook, and deterministic chunking."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import docx
import pymupdf
import pytest
from pydantic import ValidationError

from insightops.core.errors import ResourceValidationError, ServiceUnavailableError
from insightops.domain.ingestion import (
    DocumentChunk,
    IngestionJob,
    ParserTier,
    SourceKind,
    chunk_id_to_uuid,
    compute_chunk_id,
)
from insightops.ingestion.chunking import ChunkingConfig, DeterministicChunker
from insightops.ingestion.parsers import (
    DoclingParser,
    DocumentParser,
    FastDocumentParser,
    FastDocxParser,
    FastPdfParser,
    ParsedDocument,
    ParsedPage,
)


def _create_sample_pdf(path: Path) -> Path:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Q3 Gross Margin Analysis\n\nFreight surcharges in EMEA increased by 14.2% in August.",
    )
    # Draw a crisp 2x2 bordered table for pdfplumber extraction
    rect_x = [72, 220, 380]
    rect_y = [150, 180, 210]
    for y in rect_y:
        page1.draw_line((rect_x[0], y), (rect_x[-1], y))
    for x in rect_x:
        page1.draw_line((x, rect_y[0]), (x, rect_y[-1]))
    page1.insert_text((80, 170), "Region")
    page1.insert_text((230, 170), "Margin Delta")
    page1.insert_text((80, 200), "EMEA")
    page1.insert_text((230, 200), "-210 bps")

    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Supplier Renegotiation Update\n\nNew carrier contracts take effect on October 1.",
    )
    doc.save(str(path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return path


def _create_sample_docx(path: Path) -> Path:
    document = docx.Document()
    document.add_heading("Executive Summary", level=1)
    document.add_paragraph(
        "Enterprise gross margin declined primarily due to APAC promotional discounts."
    )
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Segment"
    table.cell(0, 1).text = "Variance"
    table.cell(1, 0).text = "APAC"
    table.cell(1, 1).text = "-$1.4M"
    document.add_page_break()  # type: ignore[no-untyped-call]
    document.add_heading("Mitigation Plan", level=2)
    document.add_paragraph("Tighten discount approval thresholds above 15% starting Q4.")
    document.save(str(path))
    return path


async def test_fast_pdf_parser_extracts_pages_tables_and_exact_offsets(tmp_path: Path) -> None:
    """FastPdfParser preserves page boundaries, extracted tables, and full_text offsets."""
    pdf_path = _create_sample_pdf(tmp_path / "margin_report.pdf")
    parser = FastPdfParser()
    assert isinstance(parser, DocumentParser)
    assert parser.tier == ParserTier.FAST

    parsed = await parser.parse(pdf_path)
    assert parsed.parser_tier == ParserTier.FAST
    assert len(parsed.pages) == 2
    assert len(parsed.tables) >= 1
    assert "Freight surcharges in EMEA" in parsed.pages[0].text
    assert "New carrier contracts" in parsed.pages[1].text
    for page in parsed.pages:
        assert parsed.full_text[page.char_start : page.char_end] == page.text
    for table in parsed.tables:
        assert parsed.full_text[table.char_start : table.char_end] == table.markdown


async def test_fast_docx_and_text_parser_preserve_structure_and_offsets(tmp_path: Path) -> None:
    """FastDocxParser and FastDocumentParser preserve headings, tables, page breaks, and spans."""
    docx_path = _create_sample_docx(tmp_path / "board_memo.docx")
    dispatcher = FastDocumentParser()

    parsed_docx = await dispatcher.parse(docx_path)
    assert parsed_docx.parser_tier == ParserTier.FAST
    assert len(parsed_docx.pages) == 2
    assert "# Executive Summary" in parsed_docx.pages[0].text
    assert "## Mitigation Plan" in parsed_docx.pages[1].text
    assert len(parsed_docx.tables) == 1
    assert parsed_docx.tables[0].headers == ("Segment", "Variance")
    assert parsed_docx.tables[0].rows == (("APAC", "-$1.4M"),)

    md_path = tmp_path / "notes.md"
    md_path.write_text("# Overview\n\nPlain markdown note.", encoding="utf-8")
    parsed_md = await dispatcher.parse(md_path)
    assert parsed_md.full_text == "# Overview\n\nPlain markdown note."
    assert len(parsed_md.pages) == 1

    unsupported = tmp_path / "archive.zip"
    unsupported.write_bytes(b"PK\x03\x04")
    with pytest.raises(ResourceValidationError):
        await dispatcher.parse(unsupported)

    with pytest.raises(ResourceValidationError):
        await FastDocxParser().parse(tmp_path / "missing.docx")


async def test_docling_lazy_adapter_runs_before_parse_hook_and_handles_missing_extra(
    tmp_path: Path,
) -> None:
    """DoclingParser invokes before_parse_hook before converter creation and errors if missing."""
    pdf_path = _create_sample_pdf(tmp_path / "scanned_invoice.pdf")
    events: list[str] = []

    async def flush_ollama_hook() -> None:
        events.append("before_parse_hook")

    # 1. Without docling installed in default .venv, raises ServiceUnavailableError AFTER hook
    parser_uninstalled = DoclingParser(before_parse_hook=flush_ollama_hook)
    assert parser_uninstalled.tier == ParserTier.DEEP
    with pytest.raises(ServiceUnavailableError, match="deep-ocr"):
        await parser_uninstalled.parse(pdf_path)
    assert events == ["before_parse_hook"]

    # 2. With injected converter factory, executes hook -> factory -> convert in strict order
    events.clear()

    class _FakeDoclingDoc:
        def export_to_markdown(self) -> str:
            return "# OCR Page 1\n\nExtracted text from scan."

        def export_to_markdown_pages(self) -> list[str]:
            return ["# OCR Page 1\n\nExtracted text from scan.", "## OCR Page 2\n\nTotals."]

    class _FakeConverter:
        def convert(self, path_str: str) -> SimpleNamespace:
            events.append(f"convert:{Path(path_str).name}")
            return SimpleNamespace(document=_FakeDoclingDoc())

    def factory() -> _FakeConverter:
        events.append("converter_factory")
        return _FakeConverter()

    parser_injected = DoclingParser(
        before_parse_hook=flush_ollama_hook,
        converter_factory=factory,
    )
    parsed = await parser_injected.parse(pdf_path)

    assert events == [
        "before_parse_hook",
        "converter_factory",
        f"convert:{pdf_path.name}",
    ]
    assert parsed.parser_tier == ParserTier.DEEP
    assert len(parsed.pages) == 2
    assert parsed.full_text[parsed.pages[1].char_start : parsed.pages[1].char_end] == (
        "## OCR Page 2\n\nTotals."
    )


async def test_deterministic_chunker_span_invariants_and_idempotent_ids(tmp_path: Path) -> None:
    """DeterministicChunker guarantees exact full_text spans, tables, and stable IDs."""
    docx_path = _create_sample_docx(tmp_path / "board_memo.docx")
    parsed = await FastDocumentParser().parse(docx_path)

    chunker = DeterministicChunker(ChunkingConfig(max_chunk_chars=220, chunk_overlap_chars=40))
    doc_id = uuid4()
    chunks_first = chunker.chunk_document(parsed, document_id=doc_id)
    chunks_second = chunker.chunk_document(parsed, document_id=doc_id)

    assert len(chunks_first) >= 3
    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]
    assert [c.id for c in chunks_first] == [c.id for c in chunks_second]
    assert any(c.is_table for c in chunks_first)
    assert any(c.section_heading == "Executive Summary" for c in chunks_first)
    assert any(c.section_heading == "Mitigation Plan" for c in chunks_first)

    for idx, chunk in enumerate(chunks_first):
        assert chunk.chunk_index == idx
        assert parsed.full_text[chunk.char_start : chunk.char_end] == chunk.text
        expected_id = compute_chunk_id(
            parsed.content_hash, chunk.page_number, chunk.char_start, chunk.char_end
        )
        assert chunk.chunk_id == expected_id
        assert chunk.id == chunk_id_to_uuid(expected_id)

        evidence = chunk.to_evidence_ref(source_id=f"doc:{parsed.filename}")
        assert evidence.char_start == chunk.char_start
        assert evidence.char_end == chunk.char_end
        assert evidence.page_number == chunk.page_number
        assert parsed.full_text[evidence.char_start : evidence.char_end] == chunk.text


def test_chunker_handles_oversized_paragraphs_and_validates_config() -> None:
    """Oversized paragraphs split cleanly with overlap while keeping exact span invariants."""
    with pytest.raises(ValidationError):
        ChunkingConfig(max_chunk_chars=100, chunk_overlap_chars=100)

    long_para = " ".join(f"Sentence number {i} reports margin variance in EMEA." for i in range(25))
    doc_hash = "a" * 64
    parsed = ParsedDocument(
        source_uri="file:///tmp/long.txt",
        filename="long.txt",
        mime_type="text/plain",
        content_hash=doc_hash,
        parser_tier=ParserTier.FAST,
        full_text=long_para,
        pages=(ParsedPage(page_number=1, text=long_para, char_start=0, char_end=len(long_para)),),
    )
    chunker = DeterministicChunker(ChunkingConfig(max_chunk_chars=180, chunk_overlap_chars=30))
    chunks = chunker.chunk_document(parsed, document_id=uuid4())

    assert len(chunks) > 3
    for chunk in chunks:
        assert len(chunk.text) <= 180
        assert parsed.full_text[chunk.char_start : chunk.char_end] == chunk.text
    # Adjacent chunks overlap in character range
    assert chunks[1].char_start < chunks[0].char_end


def test_ingestion_domain_model_validation_guards() -> None:
    """IngestionJob and DocumentChunk reject naive datetimes and mismatched text spans."""
    with pytest.raises(ValidationError):
        IngestionJob(
            source_uri="file:///tmp/a.pdf",
            source_kind=SourceKind.DOCUMENT,
            content_hash="a" * 64,
            parser_tier=ParserTier.FAST,
            started_at=datetime(2026, 1, 1),  # naive
        )

    chunk_id = compute_chunk_id("b" * 64, 1, 0, 5)
    with pytest.raises(ValidationError):
        DocumentChunk(
            id=chunk_id_to_uuid(chunk_id),
            document_id=uuid4(),
            chunk_id=chunk_id,
            chunk_index=0,
            page_number=1,
            char_start=0,
            char_end=10,
            text="short",
            content_hash="b" * 64,
        )
