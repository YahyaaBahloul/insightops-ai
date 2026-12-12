"""Async repository for ingestion job status, deduplication, and chunk lineage."""

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from insightops.domain.ingestion import (
    DocumentChunk,
    IngestionJob,
    IngestionJobStatus,
    ParserTier,
    SourceDocument,
    SourceKind,
)
from insightops.persistence.models import (
    DocumentChunkRecord,
    IngestionJobRecord,
    SourceDocumentRecord,
)


def _record_to_job(record: IngestionJobRecord) -> IngestionJob:
    return IngestionJob(
        id=record.id,
        source_uri=record.source_uri,
        source_kind=SourceKind(record.source_kind),
        content_hash=record.content_hash,
        status=IngestionJobStatus(record.status),
        parser_tier=ParserTier(record.parser_tier),
        row_count=record.row_count,
        chunk_count=record.chunk_count,
        error_message=record.error_message,
        metadata=dict(record.metadata_json),
        started_at=record.started_at,
        completed_at=record.completed_at,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _record_to_document(record: SourceDocumentRecord) -> SourceDocument:
    return SourceDocument(
        id=record.id,
        ingestion_job_id=record.ingestion_job_id,
        source_uri=record.source_uri,
        filename=record.filename,
        mime_type=record.mime_type,
        source_kind=SourceKind(record.source_kind),
        content_hash=record.content_hash,
        parser_tier=ParserTier(record.parser_tier),
        page_count=record.page_count,
        row_count=record.row_count,
        chunk_count=record.chunk_count,
        char_count=record.char_count,
        metadata=dict(record.metadata_json),
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _record_to_chunk(record: DocumentChunkRecord) -> DocumentChunk:
    return DocumentChunk(
        id=record.id,
        document_id=record.document_id,
        chunk_id=record.chunk_id,
        chunk_index=record.chunk_index,
        page_number=record.page_number,
        char_start=record.char_start,
        char_end=record.char_end,
        text=record.text,
        section_heading=record.section_heading,
        is_table=record.is_table,
        content_hash=record.content_hash,
        metadata=dict(record.metadata_json),
        created_at=record.created_at,
    )


class IngestionRepository:
    """Async repository for ingestion job tracking, SHA-256 deduplication, and chunks."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_job(self, job: IngestionJob) -> IngestionJob:
        """Persist a new IngestionJob record."""
        record = IngestionJobRecord(
            id=job.id,
            source_uri=job.source_uri,
            source_kind=job.source_kind.value,
            content_hash=job.content_hash,
            status=job.status.value,
            parser_tier=job.parser_tier.value,
            row_count=job.row_count,
            chunk_count=job.chunk_count,
            error_message=job.error_message,
            metadata_json=dict(job.metadata),
            started_at=job.started_at,
            completed_at=job.completed_at,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )
        self._session.add(record)
        await self._session.flush()
        return _record_to_job(record)

    async def get_job(self, job_id: UUID) -> IngestionJob | None:
        """Fetch an IngestionJob by UUID."""
        stmt = select(IngestionJobRecord).where(IngestionJobRecord.id == job_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        return _record_to_job(record) if record is not None else None

    async def update_job_status(
        self,
        job_id: UUID,
        status: IngestionJobStatus,
        *,
        row_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
        completed_at: datetime | None = None,
    ) -> IngestionJob:
        """Update status, counters, and timestamps for an existing IngestionJob."""
        stmt = select(IngestionJobRecord).where(IngestionJobRecord.id == job_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        if record is None:
            raise LookupError(f"IngestionJob {job_id} does not exist")

        now = datetime.now(UTC)
        record.status = status.value
        if row_count is not None:
            record.row_count = row_count
        if chunk_count is not None:
            record.chunk_count = chunk_count
        if error_message is not None:
            record.error_message = error_message
        if completed_at is not None:
            record.completed_at = completed_at
        elif status in {
            IngestionJobStatus.COMPLETED,
            IngestionJobStatus.SKIPPED,
            IngestionJobStatus.FAILED,
        }:
            record.completed_at = now
        record.updated_at = now
        await self._session.flush()
        return _record_to_job(record)

    async def find_document_by_hash(self, content_hash: str) -> SourceDocument | None:
        """Return an existing SourceDocument matching a SHA-256 content hash, if any."""
        stmt = select(SourceDocumentRecord).where(SourceDocumentRecord.content_hash == content_hash)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        return _record_to_document(record) if record is not None else None

    async def get_document(self, document_id: UUID) -> SourceDocument | None:
        """Fetch a SourceDocument by UUID."""
        stmt = select(SourceDocumentRecord).where(SourceDocumentRecord.id == document_id)
        record = (await self._session.execute(stmt)).scalar_one_or_none()
        return _record_to_document(record) if record is not None else None

    async def upsert_document(self, document: SourceDocument) -> SourceDocument:
        """Insert or update a SourceDocument keyed by SHA-256 content_hash."""
        existing = await self.find_document_by_hash(document.content_hash)
        if existing is not None:
            stmt = select(SourceDocumentRecord).where(SourceDocumentRecord.id == existing.id)
            record = (await self._session.execute(stmt)).scalar_one()
            record.ingestion_job_id = document.ingestion_job_id
            record.source_uri = document.source_uri
            record.filename = document.filename
            record.mime_type = document.mime_type
            record.parser_tier = document.parser_tier.value
            record.page_count = document.page_count
            record.row_count = document.row_count
            record.chunk_count = document.chunk_count
            record.char_count = document.char_count
            record.metadata_json = dict(document.metadata)
            record.updated_at = datetime.now(UTC)
            await self._session.flush()
            return _record_to_document(record)

        record = SourceDocumentRecord(
            id=document.id,
            ingestion_job_id=document.ingestion_job_id,
            source_uri=document.source_uri,
            filename=document.filename,
            mime_type=document.mime_type,
            source_kind=document.source_kind.value,
            content_hash=document.content_hash,
            parser_tier=document.parser_tier.value,
            page_count=document.page_count,
            row_count=document.row_count,
            chunk_count=document.chunk_count,
            char_count=document.char_count,
            metadata_json=dict(document.metadata),
            created_at=document.created_at,
            updated_at=document.updated_at,
        )
        self._session.add(record)
        await self._session.flush()
        return _record_to_document(record)

    async def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> list[DocumentChunk]:
        """Idempotently upsert deterministic DocumentChunk records by chunk_id."""
        if not chunks:
            return []

        values = [
            {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "text": chunk.text,
                "section_heading": chunk.section_heading,
                "is_table": chunk.is_table,
                "content_hash": chunk.content_hash,
                "metadata": dict(chunk.metadata),
                "created_at": chunk.created_at,
            }
            for chunk in chunks
        ]
        stmt = pg_insert(DocumentChunkRecord).values(values)
        upsert_stmt = stmt.on_conflict_do_update(
            index_elements=[DocumentChunkRecord.chunk_id],
            set_={
                "chunk_index": stmt.excluded.chunk_index,
                "page_number": stmt.excluded.page_number,
                "char_start": stmt.excluded.char_start,
                "char_end": stmt.excluded.char_end,
                "text": stmt.excluded.text,
                "section_heading": stmt.excluded.section_heading,
                "is_table": stmt.excluded.is_table,
                "metadata": stmt.excluded.metadata,
            },
        )
        await self._session.execute(upsert_stmt)
        await self._session.flush()
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) == 1:
            return await self.list_chunks(next(iter(document_ids)))
        return list(chunks)

    async def list_chunks(self, document_id: UUID) -> list[DocumentChunk]:
        """Return all persisted chunks for a SourceDocument ordered by chunk_index."""
        stmt = (
            select(DocumentChunkRecord)
            .where(DocumentChunkRecord.document_id == document_id)
            .order_by(DocumentChunkRecord.chunk_index.asc())
        )
        records = (await self._session.execute(stmt)).scalars().all()
        return [_record_to_chunk(record) for record in records]
