"""Integration tests: PDF/DOCX/CSV ingestion -> Postgres lineage -> Qdrant hybrid retrieval."""

from pathlib import Path
from uuid import UUID, uuid4

import docx
import pymupdf
import pytest
from sqlalchemy import delete

from insightops.core.config import Settings
from insightops.domain import EvidenceSourceType, IngestionJobStatus, ParserTier, SourceKind
from insightops.ingestion import (
    ChunkingConfig,
    DeterministicChunker,
    FastDocumentParser,
    IngestionPipeline,
)
from insightops.intelligence.retrieval import (
    FastEmbedDenseEmbedder,
    FastEmbedReranker,
    FastEmbedSparseEmbedder,
    HybridRetriever,
    RetrievalFilter,
)
from insightops.persistence import (
    DatabaseManager,
    DocumentChunkRecord,
    IngestionJobRecord,
    IngestionRepository,
    SourceDocumentRecord,
)

pytestmark = pytest.mark.integration


def _write_pdf(path: Path) -> Path:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Q3 EMEA Logistics Cost Review\n\n"
        "Container freight surcharges across Northern European ports rose 18.5% in August 2026, "
        "compressing EMEA gross margin by 210 basis points.",
    )
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Warehouse Automation Program\n\n"
        "Rotterdam fulfillment center robotics reduced picking labor hours by 11% in Q3.",
    )
    doc.save(str(path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return path


def _write_docx(path: Path) -> Path:
    document = docx.Document()
    document.add_heading("APAC Pricing Strategy Memo", level=1)
    document.add_paragraph(
        "Aggressive channel partner rebates in Singapore and Tokyo reduced APAC realized "
        "net selling prices by 6.4% during Q3 2026."
    )
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "Market"
    table.cell(0, 1).text = "Rebate Rate"
    table.cell(0, 2).text = "Gross Margin Impact"
    table.cell(1, 0).text = "Singapore"
    table.cell(1, 1).text = "9.2%"
    table.cell(1, 2).text = "-180 bps"
    document.save(str(path))
    return path


def _write_csv(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "month,region,revenue_usd,cogs_usd",
                "2026-07-01,EMEA,4200000,2520000",
                "2026-08-01,EMEA,4150000,2614500",
                "2026-09-01,APAC,3100000,1922000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


async def test_end_to_end_ingestion_lineage_and_qdrant_hybrid_rerank_round_trip(
    integration_settings: Settings,
    tmp_path: Path,
) -> None:
    """Ingest PDF, DOCX, and CSV -> verify Postgres lineage, idempotency, RRF, and offsets."""
    suffix = uuid4().hex[:8]
    pdf_path = _write_pdf(tmp_path / f"emea_logistics_{suffix}.pdf")
    docx_path = _write_docx(tmp_path / f"apac_pricing_{suffix}.docx")
    csv_path = _write_csv(tmp_path / f"margin_ledger_{suffix}.csv")

    emea_entity_id = uuid4()
    apac_entity_id = uuid4()

    parser = FastDocumentParser()
    parsed_pdf = await parser.parse(pdf_path)
    parsed_docx = await parser.parse(docx_path)

    dense_embedder = FastEmbedDenseEmbedder(threads=2)
    sparse_embedder = FastEmbedSparseEmbedder(threads=2)
    reranker = FastEmbedReranker(threads=2)
    retriever = HybridRetriever.from_settings(
        integration_settings,
        collection_suffix=f"m3_{suffix}",
        dense_embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        reranker=reranker,
    )

    manager = DatabaseManager(integration_settings)
    created_doc_ids: list[UUID] = []
    created_job_ids: list[UUID] = []

    try:
        async with manager.session() as session:
            repo = IngestionRepository(session)
            pipeline = IngestionPipeline(
                repo,
                fast_parser=parser,
                chunker=DeterministicChunker(
                    ChunkingConfig(max_chunk_chars=350, chunk_overlap_chars=50)
                ),
                retriever=retriever,
            )

            # 1. Ingest PDF
            pdf_res = await pipeline.ingest_document(
                pdf_path,
                parser_tier=ParserTier.FAST,
                entity_ids=[emea_entity_id],
                source_id=f"doc:emea_logistics_{suffix}.pdf",
            )
            created_doc_ids.append(pdf_res.document.id)
            created_job_ids.append(pdf_res.job.id)

            assert pdf_res.skipped is False
            assert pdf_res.job.status == IngestionJobStatus.COMPLETED
            assert pdf_res.document.parser_tier == ParserTier.FAST
            assert pdf_res.document.chunk_count == len(pdf_res.chunks)
            assert pdf_res.indexed_chunk_count == len(pdf_res.chunks)
            assert len(pdf_res.chunks) >= 2

            # 2. Idempotent re-ingestion skips unchanged PDF
            pdf_repeat = await pipeline.ingest_document(
                pdf_path,
                parser_tier=ParserTier.FAST,
                entity_ids=[emea_entity_id],
            )
            created_job_ids.append(pdf_repeat.job.id)
            assert pdf_repeat.skipped is True
            assert pdf_repeat.job.status == IngestionJobStatus.SKIPPED
            assert pdf_repeat.document.id == pdf_res.document.id
            assert pdf_repeat.indexed_chunk_count == 0

            # 3. Force re-ingestion upserts idempotently with identical deterministic chunk_ids
            pdf_forced = await pipeline.ingest_document(
                pdf_path,
                parser_tier=ParserTier.FAST,
                entity_ids=[emea_entity_id],
                source_id=f"doc:emea_logistics_{suffix}.pdf",
                force=True,
            )
            created_job_ids.append(pdf_forced.job.id)
            assert pdf_forced.skipped is False
            assert [c.chunk_id for c in pdf_forced.chunks] == [c.chunk_id for c in pdf_res.chunks]

            # 4. Ingest DOCX
            docx_res = await pipeline.ingest_document(
                docx_path,
                parser_tier=ParserTier.FAST,
                entity_ids=[apac_entity_id],
                source_id=f"doc:apac_pricing_{suffix}.docx",
            )
            created_doc_ids.append(docx_res.document.id)
            created_job_ids.append(docx_res.job.id)
            assert docx_res.skipped is False
            assert any(c.is_table for c in docx_res.chunks)

            # 5. Ingest CSV via DuckDB profiler + idempotent skip on repeat
            csv_res = await pipeline.ingest_tabular(csv_path)
            created_doc_ids.append(csv_res.document.id)
            created_job_ids.append(csv_res.job.id)
            assert csv_res.skipped is False
            assert csv_res.document.source_kind == SourceKind.TABULAR
            assert csv_res.document.row_count == 3
            assert csv_res.profile.evidence_ref.source_type == EvidenceSourceType.SQL

            csv_repeat = await pipeline.ingest_tabular(csv_path)
            created_job_ids.append(csv_repeat.job.id)
            assert csv_repeat.skipped is True
            assert csv_repeat.profile.dataset_digest == csv_res.profile.dataset_digest

            await session.commit()

            # Verify persisted job and document lookup
            fetched_job = await repo.get_job(pdf_res.job.id)
            assert fetched_job is not None
            assert fetched_job.status == IngestionJobStatus.COMPLETED
            fetched_doc = await repo.get_document(docx_res.document.id)
            assert fetched_doc is not None
            assert fetched_doc.filename == docx_path.name

        # 6. Hybrid dense+sparse RRF search + cross-encoder reranking across both documents
        emea_hits = await retriever.search(
            "Why did EMEA gross margin drop because of freight surcharges?",
            top_k=3,
            rerank=True,
        )
        assert len(emea_hits) >= 1
        top_emea = emea_hits[0]
        assert top_emea.document_id == pdf_res.document.id
        assert "freight surcharges" in top_emea.text.lower()
        assert top_emea.rerank_score is not None
        assert top_emea.evidence_ref.source_type == EvidenceSourceType.DOCUMENT
        assert top_emea.evidence_ref.char_start is not None
        assert top_emea.evidence_ref.char_end is not None
        assert (
            parsed_pdf.full_text[top_emea.evidence_ref.char_start : top_emea.evidence_ref.char_end]
            == top_emea.text
        )

        # 7. Strict payload metadata filter restricts hits to APAC entity & DOCX document
        apac_hits = await retriever.search(
            "Singapore channel partner rebates impact on gross margin",
            top_k=3,
            filters=RetrievalFilter(
                entity_id=apac_entity_id,
                source_type=EvidenceSourceType.DOCUMENT,
            ),
            rerank=True,
        )
        assert len(apac_hits) >= 1
        assert all(hit.document_id == docx_res.document.id for hit in apac_hits)
        for hit in apac_hits:
            assert hit.evidence_ref.char_start is not None
            assert hit.evidence_ref.char_end is not None
            assert (
                parsed_docx.full_text[hit.evidence_ref.char_start : hit.evidence_ref.char_end]
                == hit.text
            )

        # 8. Filter on non-matching document_id returns empty
        empty_hits = await retriever.search(
            "freight surcharges",
            top_k=3,
            filters=RetrievalFilter(document_id=uuid4()),
        )
        assert empty_hits == []
    finally:
        await retriever.delete_collection()
        await retriever.close()
        async with manager.session() as cleanup:
            if created_doc_ids:
                await cleanup.execute(
                    delete(DocumentChunkRecord).where(
                        DocumentChunkRecord.document_id.in_(created_doc_ids)
                    )
                )
                await cleanup.execute(
                    delete(SourceDocumentRecord).where(SourceDocumentRecord.id.in_(created_doc_ids))
                )
            if created_job_ids:
                await cleanup.execute(
                    delete(IngestionJobRecord).where(IngestionJobRecord.id.in_(created_job_ids))
                )
            await cleanup.commit()
        await manager.dispose()
