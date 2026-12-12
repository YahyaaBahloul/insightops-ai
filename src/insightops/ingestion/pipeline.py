"""End-to-end idempotent ingestion orchestrator for documents and tabular datasets."""

from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from insightops.core.errors import ConfigurationError
from insightops.core.logging import get_logger
from insightops.domain.ingestion import (
    DocumentChunk,
    IngestionJob,
    IngestionJobStatus,
    ParserTier,
    SourceDocument,
    SourceKind,
)
from insightops.ingestion.chunking import DeterministicChunker
from insightops.ingestion.parsers import DocumentParser, FastDocumentParser
from insightops.ingestion.tabular import (
    DuckDBTabularProfiler,
    TabularDatasetProfile,
    compute_file_sha256,
)
from insightops.intelligence.retrieval.hybrid import HybridRetriever
from insightops.persistence.ingestion_repository import IngestionRepository

logger = get_logger(__name__)


class DocumentIngestionResult(BaseModel):
    """Result of ingesting an unstructured document through parsing, chunking, and indexing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job: IngestionJob
    document: SourceDocument
    chunks: tuple[DocumentChunk, ...]
    skipped: bool
    indexed_chunk_count: int


class TabularIngestionResult(BaseModel):
    """Result of profiling and recording lineage for a CSV or Parquet dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job: IngestionJob
    document: SourceDocument
    profile: TabularDatasetProfile
    skipped: bool


class IngestionPipeline:
    """Coordinates idempotent hashing, parsing/profiling, Postgres lineage, and Qdrant indexing."""

    def __init__(
        self,
        repository: IngestionRepository,
        *,
        fast_parser: DocumentParser | None = None,
        deep_parser: DocumentParser | None = None,
        chunker: DeterministicChunker | None = None,
        tabular_profiler: DuckDBTabularProfiler | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self._repo = repository
        self._fast_parser: DocumentParser = fast_parser or FastDocumentParser()
        self._deep_parser: DocumentParser | None = deep_parser
        self._chunker = chunker or DeterministicChunker()
        self._profiler = tabular_profiler or DuckDBTabularProfiler()
        self._retriever = retriever

    def _select_parser(self, parser_tier: ParserTier) -> DocumentParser:
        if parser_tier == ParserTier.FAST:
            return self._fast_parser
        if parser_tier == ParserTier.DEEP:
            if self._deep_parser is None:
                raise ConfigurationError(
                    "Deep parser tier requested but no deep DocumentParser was configured."
                )
            return self._deep_parser
        raise ConfigurationError(
            f"Unsupported document parser tier: {parser_tier.value}",
            details={"parser_tier": parser_tier.value},
        )

    async def ingest_document(
        self,
        path: Path,
        *,
        parser_tier: ParserTier = ParserTier.FAST,
        entity_ids: Sequence[UUID] = (),
        source_id: str | None = None,
        force: bool = False,
    ) -> DocumentIngestionResult:
        """Ingest a PDF/DOCX/text document idempotently with full lineage and hybrid indexing."""
        resolved = path.resolve()
        content_hash = compute_file_sha256(resolved)

        existing = await self._repo.find_document_by_hash(content_hash)
        if existing is not None and not force:
            existing_chunks = await self._repo.list_chunks(existing.id)
            skipped_job = await self._repo.create_job(
                IngestionJob(
                    source_uri=resolved.as_uri(),
                    source_kind=SourceKind.DOCUMENT,
                    content_hash=content_hash,
                    status=IngestionJobStatus.SKIPPED,
                    parser_tier=existing.parser_tier,
                    chunk_count=len(existing_chunks),
                    metadata={"reason": "unchanged_content_hash", "document_id": str(existing.id)},
                )
            )
            skipped_job = await self._repo.update_job_status(
                skipped_job.id,
                IngestionJobStatus.SKIPPED,
                chunk_count=len(existing_chunks),
            )
            logger.info(
                "document_ingestion_skipped",
                filename=resolved.name,
                content_hash=content_hash[:12],
                document_id=str(existing.id),
            )
            return DocumentIngestionResult(
                job=skipped_job,
                document=existing,
                chunks=tuple(existing_chunks),
                skipped=True,
                indexed_chunk_count=0,
            )

        parser = self._select_parser(parser_tier)
        job = await self._repo.create_job(
            IngestionJob(
                source_uri=resolved.as_uri(),
                source_kind=SourceKind.DOCUMENT,
                content_hash=content_hash,
                status=IngestionJobStatus.RUNNING,
                parser_tier=parser.tier,
            )
        )

        try:
            parsed = await parser.parse(resolved)
            doc_model = SourceDocument(
                id=existing.id
                if existing is not None
                else SourceDocument(
                    source_uri=parsed.source_uri,
                    filename=parsed.filename,
                    mime_type=parsed.mime_type,
                    source_kind=SourceKind.DOCUMENT,
                    content_hash=parsed.content_hash,
                    parser_tier=parsed.parser_tier,
                ).id,
                ingestion_job_id=job.id,
                source_uri=parsed.source_uri,
                filename=parsed.filename,
                mime_type=parsed.mime_type,
                source_kind=SourceKind.DOCUMENT,
                content_hash=parsed.content_hash,
                parser_tier=parsed.parser_tier,
                page_count=max(1, len(parsed.pages)),
                chunk_count=0,
                char_count=len(parsed.full_text),
                metadata=dict(parsed.metadata),
            )
            stored_doc = await self._repo.upsert_document(doc_model)
            chunks = self._chunker.chunk_document(parsed, document_id=stored_doc.id)
            stored_chunks = await self._repo.upsert_chunks(chunks)

            updated_doc = await self._repo.upsert_document(
                stored_doc.model_copy(update={"chunk_count": len(stored_chunks)})
            )

            indexed_count = 0
            if self._retriever is not None and stored_chunks:
                resolved_source_id = source_id or f"doc:{resolved.name}"
                indexed_count = await self._retriever.index_chunks(
                    stored_chunks,
                    source_id=resolved_source_id,
                    entity_ids=entity_ids,
                )

            completed_job = await self._repo.update_job_status(
                job.id,
                IngestionJobStatus.COMPLETED,
                chunk_count=len(stored_chunks),
            )
            logger.info(
                "document_ingestion_completed",
                filename=resolved.name,
                parser_tier=parser.tier.value,
                chunk_count=len(stored_chunks),
                indexed_count=indexed_count,
            )
            return DocumentIngestionResult(
                job=completed_job,
                document=updated_doc,
                chunks=tuple(stored_chunks),
                skipped=False,
                indexed_chunk_count=indexed_count,
            )
        except Exception as exc:
            await self._repo.update_job_status(
                job.id,
                IngestionJobStatus.FAILED,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            raise

    async def ingest_tabular(
        self,
        path: Path,
        *,
        source_id: str | None = None,
        force: bool = False,
    ) -> TabularIngestionResult:
        """Profile a CSV/Parquet file via DuckDB and persist lineage idempotently."""
        resolved = path.resolve()
        content_hash = compute_file_sha256(resolved)

        existing = await self._repo.find_document_by_hash(content_hash)
        if existing is not None and not force and "tabular_profile" in existing.metadata:
            cached_profile = TabularDatasetProfile.model_validate(
                existing.metadata["tabular_profile"]
            )
            skipped_job = await self._repo.create_job(
                IngestionJob(
                    source_uri=resolved.as_uri(),
                    source_kind=SourceKind.TABULAR,
                    content_hash=content_hash,
                    status=IngestionJobStatus.SKIPPED,
                    parser_tier=ParserTier.TABULAR,
                    row_count=cached_profile.row_count,
                    metadata={"reason": "unchanged_content_hash", "document_id": str(existing.id)},
                )
            )
            skipped_job = await self._repo.update_job_status(
                skipped_job.id,
                IngestionJobStatus.SKIPPED,
                row_count=cached_profile.row_count,
            )
            return TabularIngestionResult(
                job=skipped_job,
                document=existing,
                profile=cached_profile,
                skipped=True,
            )

        job = await self._repo.create_job(
            IngestionJob(
                source_uri=resolved.as_uri(),
                source_kind=SourceKind.TABULAR,
                content_hash=content_hash,
                status=IngestionJobStatus.RUNNING,
                parser_tier=ParserTier.TABULAR,
            )
        )
        try:
            profile = self._profiler.profile(resolved, source_id=source_id)
            mime_type = "text/csv" if profile.format == "csv" else "application/vnd.apache.parquet"
            doc = SourceDocument(
                ingestion_job_id=job.id,
                source_uri=profile.source_uri,
                filename=profile.filename,
                mime_type=mime_type,
                source_kind=SourceKind.TABULAR,
                content_hash=profile.content_hash,
                parser_tier=ParserTier.TABULAR,
                row_count=profile.row_count,
                chunk_count=0,
                char_count=0,
                metadata={
                    "dataset_digest": profile.dataset_digest,
                    "tabular_profile": profile.model_dump(mode="json"),
                },
            )
            stored_doc = await self._repo.upsert_document(doc)
            completed_job = await self._repo.update_job_status(
                job.id,
                IngestionJobStatus.COMPLETED,
                row_count=profile.row_count,
            )
            return TabularIngestionResult(
                job=completed_job,
                document=stored_doc,
                profile=profile,
                skipped=False,
            )
        except Exception as exc:
            await self._repo.update_job_status(
                job.id,
                IngestionJobStatus.FAILED,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            raise
