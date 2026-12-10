"""Epistemic reasoning domain models: Claims, Hypotheses, and ContradictionWitnesses."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from insightops.domain.entities import _require_non_blank
from insightops.domain.evidence import EvidenceRef, _require_tz_aware


class EpistemicStatus(StrEnum):
    """Adjudication status produced by the neuro-symbolic verification pipeline."""

    VERIFIED = "VERIFIED"
    REFUTED = "REFUTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class Claim(BaseModel):
    """Atomic factual or analytical assertion backed by EvidenceRef citations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    statement: str = Field(min_length=1, max_length=4000)
    status: EpistemicStatus = EpistemicStatus.INSUFFICIENT_EVIDENCE
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: tuple[EvidenceRef, ...] = ()
    entity_ids: tuple[UUID, ...] = ()
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("statement")
    @classmethod
    def _validate_statement(cls, value: str) -> str:
        return _require_non_blank(value, "statement")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @model_validator(mode="after")
    def _validate_epistemic_grounding(self) -> Self:
        if self.status == EpistemicStatus.VERIFIED and len(self.evidence) == 0:
            raise ValueError("VERIFIED claim must include at least one EvidenceRef")
        return self


class Hypothesis(BaseModel):
    """Candidate root-cause explanation aggregating supporting and refuting claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    title: str = Field(min_length=1, max_length=512)
    description: str = Field(min_length=1, max_length=4000)
    status: EpistemicStatus = EpistemicStatus.INSUFFICIENT_EVIDENCE
    supporting_claims: tuple[Claim, ...] = ()
    refuting_claims: tuple[Claim, ...] = ()
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _require_non_blank(value, "title")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str) -> str:
        return _require_non_blank(value, "description")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @model_validator(mode="after")
    def _validate_hypothesis_adjudication(self) -> Self:
        if self.status == EpistemicStatus.VERIFIED and not any(
            claim.status == EpistemicStatus.VERIFIED for claim in self.supporting_claims
        ):
            raise ValueError("VERIFIED hypothesis requires at least one VERIFIED supporting claim")
        if self.status == EpistemicStatus.REFUTED and len(self.refuting_claims) == 0:
            raise ValueError("REFUTED hypothesis requires at least one refuting claim")
        return self


class ContradictionWitness(BaseModel):
    """Explicit counterexample witness emitted when claims or evidence conflict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    claim_a_id: UUID
    claim_b_id: UUID
    rule_name: str = Field(min_length=1, max_length=256)
    explanation: str = Field(min_length=1, max_length=4000)
    status: EpistemicStatus = EpistemicStatus.CONTRADICTED
    conflicting_evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    detected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("rule_name")
    @classmethod
    def _validate_rule_name(cls, value: str) -> str:
        return _require_non_blank(value, "rule_name")

    @field_validator("explanation")
    @classmethod
    def _validate_explanation(cls, value: str) -> str:
        return _require_non_blank(value, "explanation")

    @field_validator("detected_at")
    @classmethod
    def _validate_detected_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @model_validator(mode="after")
    def _validate_witness_invariants(self) -> Self:
        if self.claim_a_id == self.claim_b_id:
            raise ValueError("ContradictionWitness requires two distinct claim IDs")
        if self.status != EpistemicStatus.CONTRADICTED:
            raise ValueError("ContradictionWitness status must be CONTRADICTED")
        return self
