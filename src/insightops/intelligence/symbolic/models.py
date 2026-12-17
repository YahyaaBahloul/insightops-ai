"""Shared immutable output contracts for the deterministic symbolic verification engine."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from insightops.domain.epistemic import ContradictionWitness, EpistemicStatus
from insightops.domain.evidence import EvidenceRef


class VerificationSeverity(StrEnum):
    """Severity level of an emitted symbolic verification finding."""

    INFO = "info"
    WARNING = "warning"
    VIOLATION = "violation"


class VerificationLayer(StrEnum):
    """Deterministic verification layer responsible for a finding or witness."""

    ACCOUNTING = "accounting"
    TEMPORAL = "temporal"
    DATALOG = "datalog"
    POLICY = "policy"
    SMT = "smt"
    EPISTEMIC = "epistemic"


class CounterexampleWitness(BaseModel):
    """Explicit counterexample or minimal UNSAT core emitted for agent self-correction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    layer: VerificationLayer
    rule_name: str = Field(min_length=1, max_length=256)
    explanation: str = Field(min_length=1, max_length=4000)
    conflicting_ids: tuple[str, ...] = ()
    expected: dict[str, Any] = Field(default_factory=dict)
    observed: dict[str, Any] = Field(default_factory=dict)
    evidence: tuple[EvidenceRef, ...] = ()
    repair_hint: str | None = Field(default=None, max_length=2000)


class VerificationFinding(BaseModel):
    """Single deterministic check result (passed, warning, or violation)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    layer: VerificationLayer
    rule_name: str = Field(min_length=1, max_length=256)
    passed: bool
    severity: VerificationSeverity
    summary: str = Field(min_length=1, max_length=2000)
    details: dict[str, Any] = Field(default_factory=dict)
    evidence: tuple[EvidenceRef, ...] = ()
    counterexample: CounterexampleWitness | None = None
    repair_hint: str | None = Field(default=None, max_length=2000)


class VerificationReport(BaseModel):
    """Complete deterministic adjudication output ready for LangGraph self-correction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    overall_status: EpistemicStatus
    passed_checks: tuple[VerificationFinding, ...] = ()
    violations: tuple[VerificationFinding, ...] = ()
    warnings: tuple[VerificationFinding, ...] = ()
    contradictions: tuple[ContradictionWitness, ...] = ()
    counterexamples: tuple[CounterexampleWitness, ...] = ()
    repair_hints: tuple[str, ...] = ()
    verified_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
