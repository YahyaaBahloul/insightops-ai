"""Evidence provenance models for SQL, document, and knowledge-graph citations."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidenceSourceType(StrEnum):
    """Supported evidence provenance categories."""

    SQL = "sql"
    DOCUMENT = "document"
    KG = "kg"


def _require_tz_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime fields must be timezone-aware")
    return value


class EvidenceRef(BaseModel):
    """Immutable provenance pointer backing a claim, hypothesis, or KG element."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    source_type: EvidenceSourceType
    source_id: str = Field(min_length=1, max_length=512)
    content_hash: str = Field(min_length=8, max_length=128, pattern=r"^[0-9a-fA-F]+$")
    row_digest: str | None = Field(
        default=None,
        min_length=8,
        max_length=128,
        pattern=r"^[0-9a-fA-F]+$",
    )
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, gt=0)
    page_number: int | None = Field(default=None, ge=1)
    excerpt: str | None = Field(default=None, max_length=4000)
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("source_id")
    @classmethod
    def _validate_source_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("source_id must not be blank")
        return stripped

    @field_validator("retrieved_at")
    @classmethod
    def _validate_retrieved_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @model_validator(mode="after")
    def _validate_source_offsets(self) -> Self:
        if self.source_type == EvidenceSourceType.SQL:
            if self.row_digest is None:
                raise ValueError("SQL evidence must include row_digest")
            if self.char_start is not None or self.char_end is not None:
                raise ValueError("SQL evidence must not set char_start or char_end")
        elif self.source_type == EvidenceSourceType.DOCUMENT:
            if self.row_digest is not None:
                raise ValueError("Document evidence must not set row_digest")
            if self.char_start is None or self.char_end is None:
                raise ValueError("Document evidence must include char_start and char_end")
            if self.char_start >= self.char_end:
                raise ValueError("Document evidence requires char_start < char_end")
        elif self.source_type == EvidenceSourceType.KG and (
            self.row_digest is not None or self.char_start is not None or self.char_end is not None
        ):
            raise ValueError("KG evidence must not set row_digest, char_start, or char_end")
        return self
