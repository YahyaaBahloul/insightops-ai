"""Domain models for data ingestion lineage, documents, and deterministic chunks."""

from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from typing import Any, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from insightops.domain.evidence import EvidenceRef, EvidenceSourceType


def _require_tz_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime fields must be timezone-aware")
    return value


class ParserTier(StrEnum):
    """Parsing tier used to process a source file."""

    FAST = "fast"
    DEEP = "deep"
    TABULAR = "tabular"


class SourceKind(StrEnum):
    """High-level category of an ingested artifact."""

    DOCUMENT = "document"
    TABULAR = "tabular"


class IngestionJobStatus(StrEnum):
    """Lifecycle status of an ingestion job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


def compute_chunk_id(
    document_hash: str,
    page_number: int,
    char_start: int,
    char_end: int,
) -> str:
    """Compute deterministic SHA-256 chunk ID from document content hash and exact span."""
    payload = f"{document_hash}:{page_number}:{char_start}:{char_end}"
    return sha256(payload.encode("utf-8")).hexdigest()


def chunk_id_to_uuid(chunk_id: str) -> UUID:
    """Derive a deterministic UUID from a hex chunk_id for Postgres PK and Qdrant point ID."""
    digest = chunk_id if len(chunk_id) >= 32 else sha256(chunk_id.encode("utf-8")).hexdigest()
    return UUID(digest[:32])


class IngestionJob(BaseModel):
    """Immutable record tracking one execution of the ingestion pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    source_uri: str = Field(min_length=1, max_length=1024)
    source_kind: SourceKind
    content_hash: str = Field(min_length=8, max_length=128, pattern=r"^[0-9a-fA-F]+$")
    status: IngestionJobStatus = IngestionJobStatus.PENDING
    parser_tier: ParserTier
    row_count: int | None = Field(default=None, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    error_message: str | None = Field(default=None, max_length=4000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("started_at", "created_at", "updated_at")
    @classmethod
    def _validate_required_datetimes(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @field_validator("completed_at")
    @classmethod
    def _validate_completed_at(cls, value: datetime | None) -> datetime | None:
        return _require_tz_aware(value) if value is not None else None


class SourceDocument(BaseModel):
    """Immutable metadata and lineage record for an ingested file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    ingestion_job_id: UUID | None = None
    source_uri: str = Field(min_length=1, max_length=1024)
    filename: str = Field(min_length=1, max_length=512)
    mime_type: str = Field(min_length=1, max_length=128)
    source_kind: SourceKind
    content_hash: str = Field(min_length=8, max_length=128, pattern=r"^[0-9a-fA-F]+$")
    parser_tier: ParserTier
    page_count: int | None = Field(default=None, ge=1)
    row_count: int | None = Field(default=None, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    char_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at", "updated_at")
    @classmethod
    def _validate_datetimes(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class DocumentChunk(BaseModel):
    """Deterministic span-preserving text chunk linked to a SourceDocument."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID
    document_id: UUID
    chunk_id: str = Field(min_length=16, max_length=128, pattern=r"^[0-9a-fA-F]+$")
    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    text: str = Field(min_length=1)
    section_heading: str | None = Field(default=None, max_length=512)
    is_table: bool = False
    content_hash: str = Field(min_length=8, max_length=128, pattern=r"^[0-9a-fA-F]+$")
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if self.char_start >= self.char_end:
            raise ValueError("DocumentChunk requires char_start < char_end")
        expected_len = self.char_end - self.char_start
        if len(self.text) != expected_len:
            raise ValueError(
                f"DocumentChunk text length ({len(self.text)}) must equal "
                f"char_end - char_start ({expected_len})"
            )
        return self

    def to_evidence_ref(self, *, source_id: str) -> EvidenceRef:
        """Build a validated document EvidenceRef pointing to this chunk's exact span."""
        return EvidenceRef(
            source_type=EvidenceSourceType.DOCUMENT,
            source_id=source_id,
            content_hash=self.content_hash,
            page_number=self.page_number,
            char_start=self.char_start,
            char_end=self.char_end,
            excerpt=self.text[:4000],
        )
