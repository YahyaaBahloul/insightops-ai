"""Canonical business entity and alias resolution domain models."""

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from insightops.domain.evidence import _require_tz_aware

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class EntityType(StrEnum):
    """Canonical enterprise entity categories."""

    ORGANIZATION = "organization"
    PRODUCT = "product"
    REGION = "region"
    METRIC = "metric"
    EVENT = "event"
    PERSON = "person"
    ACCOUNT = "account"
    POLICY = "policy"
    SEGMENT = "segment"


class AliasMatchMethod(StrEnum):
    """How a surface string resolved to a canonical entity."""

    EXACT = "exact"
    NORMALIZED = "normalized"
    TRIGRAM = "trigram"
    MANUAL = "manual"


def normalize_entity_name(value: str) -> str:
    """Normalize an entity or alias string for deterministic matching."""
    cleaned = _NON_ALNUM_RE.sub(" ", value.strip().lower())
    return " ".join(cleaned.split())


def _require_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank")
    return stripped


class Entity(BaseModel):
    """Canonical enterprise entity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    entity_type: EntityType
    canonical_name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=2000)
    attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("canonical_name")
    @classmethod
    def _validate_canonical_name(cls, value: str) -> str:
        return _require_non_blank(value, "canonical_name")

    @field_validator("created_at", "updated_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class EntityAlias(BaseModel):
    """Surface alias mapped to a canonical Entity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    entity_id: UUID
    alias: str = Field(min_length=1, max_length=256)
    match_method: AliasMatchMethod = AliasMatchMethod.EXACT
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("alias")
    @classmethod
    def _validate_alias(cls, value: str) -> str:
        return _require_non_blank(value, "alias")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class EntityResolutionResult(BaseModel):
    """Scored canonical entity match returned by the entity registry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity: Entity
    matched_alias: str = Field(min_length=1, max_length=256)
    match_method: AliasMatchMethod
    confidence: float = Field(ge=0.0, le=1.0)
