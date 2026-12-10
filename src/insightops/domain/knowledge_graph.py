"""Canonical Knowledge Graph node and edge domain models with temporal bounds."""

from datetime import UTC, datetime
from typing import Any, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from insightops.domain.entities import EntityType, _require_non_blank
from insightops.domain.evidence import EvidenceRef, _require_tz_aware


class KGNode(BaseModel):
    """Typed Knowledge Graph node with optional temporal validity bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    entity_id: UUID | None = None
    node_type: EntityType
    label: str = Field(min_length=1, max_length=256)
    properties: dict[str, Any] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _require_non_blank(value, "label")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @field_validator("valid_from", "valid_to")
    @classmethod
    def _validate_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value)
        return None

    @model_validator(mode="after")
    def _validate_temporal_bounds(self) -> Self:
        if (
            self.valid_from is not None
            and self.valid_to is not None
            and self.valid_from > self.valid_to
        ):
            raise ValueError("valid_from must be less than or equal to valid_to")
        return self


class KGEdge(BaseModel):
    """Directed, evidence-backed Knowledge Graph relation between two nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    source_node_id: UUID
    target_node_id: UUID
    relation_type: str = Field(min_length=1, max_length=128)
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    properties: dict[str, Any] = Field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("relation_type")
    @classmethod
    def _validate_relation_type(cls, value: str) -> str:
        return _require_non_blank(value, "relation_type")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @field_validator("valid_from", "valid_to")
    @classmethod
    def _validate_optional_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value)
        return None

    @model_validator(mode="after")
    def _validate_edge_invariants(self) -> Self:
        if self.source_node_id == self.target_node_id:
            raise ValueError("KGEdge cannot be a self-loop")
        if (
            self.valid_from is not None
            and self.valid_to is not None
            and self.valid_from > self.valid_to
        ):
            raise ValueError("valid_from must be less than or equal to valid_to")
        return self
