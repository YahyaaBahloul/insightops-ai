"""Typed state, flat LLM tool/extraction schemas, and InvestigationReport contracts."""

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from insightops.agents.tools.registry import ToolExecutionRecord, ToolName
from insightops.agents.tools.sql_tool import TableSchemaInfo
from insightops.domain.epistemic import Claim, ContradictionWitness, EpistemicStatus, Hypothesis
from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.symbolic import (
    CounterexampleWitness,
    FactStore,
    NumericFact,
    PolicyOperator,
    PolicyRule,
    RelationalFact,
    SegmentPeriodPerformance,
    TemporalEvent,
    VerificationReport,
)

# --- Flat Pydantic schemas optimized for reliable 4B local LLM JSON decoding ---


def _require_non_blank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("value must not be blank")
    return stripped


class SQLToolCall(BaseModel):
    """Explicit typed SQL query call requiring non-empty SELECT/WITH SQL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sql: str = Field(
        min_length=1,
        max_length=1000,
        description=(
            "Single read-only PostgreSQL SELECT query using ONLY exact table and column names "
            "from the Live PostgreSQL Schema Catalog."
        ),
    )

    @field_validator("sql")
    @classmethod
    def _validate_sql(cls, value: str) -> str:
        return _require_non_blank(value)


class DocumentSearchCall(BaseModel):
    """Explicit typed hybrid document search call requiring a non-empty query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=160,
        description="Short keyword search query (3-12 words) for decrees, contracts, or memos.",
    )
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _require_non_blank(value)


class KGTraversalCall(BaseModel):
    """Explicit typed Knowledge Graph traversal call requiring a non-empty entity_query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_query: str = Field(
        min_length=1,
        max_length=80,
        description="Short exact entity name (person or organization, 2-5 words, NOT a sentence).",
    )
    target_query: str | None = Field(
        default=None,
        max_length=80,
        description="Optional second short entity name to trace a path toward.",
    )
    max_hops: int = Field(default=3, ge=1, le=6)

    @field_validator("entity_query")
    @classmethod
    def _validate_entity_query(cls, value: str) -> str:
        return _require_non_blank(value)


class DetectiveToolPlan(BaseModel):
    """Unambiguous typed planner output separating SQL, document search, and KG calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rationale: str = Field(
        min_length=1,
        max_length=1000,
        description="Brief 1-sentence rationale for the planned tool calls.",
    )
    sql_queries: list[SQLToolCall] = Field(default_factory=list)
    document_queries: list[DocumentSearchCall] = Field(default_factory=list)
    kg_queries: list[KGTraversalCall] = Field(default_factory=list)


class ProposedNumericFact(BaseModel):
    """LLM-extracted quantitative fact bound to a retrieved EvidenceRef integer index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str = Field(min_length=1, max_length=128)
    metric: str = Field(
        min_length=1,
        max_length=128,
        description="Canonical snake_case metric name shared across sources and policy rules.",
    )
    value: float
    entity: str = Field(
        min_length=1,
        max_length=256,
        description="Canonical record, dossier, or organization ID (shared across sources).",
    )
    period: str = Field(
        min_length=1, max_length=64, description="Time period (e.g. 2026 or 2026-Q3)."
    )
    unit: str = Field(default="EUR", min_length=1, max_length=64)
    evidence_idx: int = Field(
        ge=0,
        description="Required 0-based integer index from the Retrieved Evidence Catalog.",
    )


class ProposedPolicyRule(BaseModel):
    """LLM-extracted numeric policy ceiling/floor bound to a retrieved EvidenceRef index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=256)
    metric: str = Field(
        min_length=1,
        max_length=128,
        description="MUST match the exact `metric` name of the NumericFact it constrains.",
    )
    operator: PolicyOperator
    threshold: float
    entity_scope: str | None = Field(
        default=None,
        description="Optional entity ID matching NumericFact.entity (or null for all).",
    )
    period_scope: str | None = Field(
        default=None,
        description="Optional period matching NumericFact.period (or null for all).",
    )
    evidence_idx: int = Field(
        ge=0,
        description="Required 0-based integer index from the Retrieved Evidence Catalog.",
    )


class ProposedRelationalFact(BaseModel):
    """LLM-extracted categorical/relational fact bound to a retrieved EvidenceRef index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str = Field(min_length=1, max_length=128)
    predicate: str = Field(
        min_length=1,
        max_length=128,
        description="UPPERCASE predicate (e.g. CONTRACT_TYPE, STATUS, ELIGIBILITY).",
    )
    subject: str = Field(
        min_length=1,
        max_length=256,
        description="Canonical subject ID (same across SQL and Document sources).",
    )
    target: str = Field(
        min_length=1, max_length=256, description="Exact categorical value or target."
    )
    evidence_idx: int = Field(
        ge=0,
        description="Required 0-based integer index from the Retrieved Evidence Catalog.",
    )


class ProposedMixShiftSegment(BaseModel):
    """LLM-extracted two-period segment performance row for Simpson's paradox checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    segment: str = Field(min_length=1, max_length=256, description="Clean region or segment name.")
    p1_numerator: float
    p1_denominator: float = Field(gt=0.0)
    p2_numerator: float
    p2_denominator: float = Field(gt=0.0)
    evidence_idx: int = Field(
        ge=0,
        description="Required 0-based integer index from the Retrieved Evidence Catalog.",
    )


class ProposedTemporalEvent(BaseModel):
    """LLM-extracted timestamped event bound to a retrieved EvidenceRef integer index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=256)
    entity: str = Field(default="global", min_length=1, max_length=256)
    occurred_at: datetime = Field(description="ISO-8601 timestamp (e.g. '2026-08-15T00:00:00Z').")
    evidence_idx: int = Field(
        ge=0,
        description="Required 0-based integer index from the Retrieved Evidence Catalog.",
    )


class ProposedClaim(BaseModel):
    """LLM-proposed factual claim referencing retrieved EvidenceRef integer indices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: str = Field(min_length=1, max_length=1000)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    evidence_indices: list[int] = Field(
        default_factory=list,
        description=(
            "NON-EMPTY list of 0-based integer indices from Retrieved Evidence Catalog "
            "(e.g. [0], [1, 2], [3]). Every claim MUST cite at least one index."
        ),
    )


class DetectiveExtraction(BaseModel):
    """Structured facts, policies, claims, and hypothesis extracted from gathered evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numeric_facts: list[ProposedNumericFact] = Field(default_factory=list)
    policy_rules: list[ProposedPolicyRule] = Field(default_factory=list)
    temporal_events: list[ProposedTemporalEvent] = Field(default_factory=list)
    relational_facts: list[ProposedRelationalFact] = Field(default_factory=list)
    mix_shift_segments: list[ProposedMixShiftSegment] = Field(default_factory=list)
    claims: list[ProposedClaim] = Field(default_factory=list)
    hypothesis_title: str = Field(default="", max_length=512)
    hypothesis_description: str = Field(default="", max_length=2000)


class SynthesisNarrative(BaseModel):
    """Structured final narrative constrained by deterministic symbolic verdicts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    executive_summary: str = Field(min_length=1, max_length=4000)
    key_findings: list[str] = Field(default_factory=list)


# --- Audit Trace, Final Report & Immutable LangGraph State ---


class AuditTraceStep(BaseModel):
    """Single auditable step persisted to audit_logs and returned in InvestigationReport."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int = Field(ge=0)
    iteration: int = Field(ge=0)
    node: str = Field(min_length=1, max_length=64)
    actor: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=128)
    summary: str = Field(min_length=1, max_length=2000)
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class InvestigationReport(BaseModel):
    """Complete auditable investigation output persisted to PostgreSQL and served via API."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    investigation_id: UUID
    question: str = Field(min_length=1, max_length=4000)
    status: Literal["completed", "failed"] = "completed"
    final_verdict: EpistemicStatus
    executive_summary: str = Field(min_length=1, max_length=4000)
    key_findings: tuple[str, ...] = ()
    iterations_used: int = Field(ge=0)
    max_iterations: int = Field(ge=1)
    claims: tuple[Claim, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    verification_report: VerificationReport | None = None
    contradictions: tuple[ContradictionWitness, ...] = ()
    counterexamples: tuple[CounterexampleWitness, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()
    repair_feedback: tuple[str, ...] = ()
    trace_steps: tuple[AuditTraceStep, ...] = ()
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class InvestigationState(BaseModel):
    """Immutable LangGraph workflow state carried cleanly across Detective -> Judge -> Synthesis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    investigation_id: UUID = Field(default_factory=uuid4)
    question: str = Field(min_length=1, max_length=4000)
    scope: dict[str, Any] = Field(default_factory=dict)
    sql_schema_catalog: str = ""
    sql_schema_tables: tuple[TableSchemaInfo, ...] = ()
    kg_entity_catalog: str = ""
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=4, ge=1, le=12)
    last_iteration_had_tool_error: bool = False
    needs_baseline_refinement: bool = False
    failed_modalities: tuple[ToolName, ...] = ()
    succeeded_modalities: tuple[ToolName, ...] = ()
    seen_tool_fingerprints: tuple[str, ...] = ()
    tool_records: tuple[ToolExecutionRecord, ...] = ()
    evidence_pool: tuple[EvidenceRef, ...] = ()
    numeric_facts: tuple[NumericFact, ...] = ()
    temporal_events: tuple[TemporalEvent, ...] = ()
    relational_facts: tuple[RelationalFact, ...] = ()
    policy_rules: tuple[PolicyRule, ...] = ()
    mix_shift_segments: tuple[SegmentPeriodPerformance, ...] = ()
    claims: tuple[Claim, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    latest_verification: VerificationReport | None = None
    repair_feedback: tuple[str, ...] = ()
    trace_steps: tuple[AuditTraceStep, ...] = ()
    final_verdict: EpistemicStatus = EpistemicStatus.INSUFFICIENT_EVIDENCE
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    report: InvestigationReport | None = None

    def build_fact_store(self) -> FactStore:
        """Build a fresh deterministic FactStore snapshot from accumulated grounded facts."""
        return FactStore(
            numeric_facts=self.numeric_facts,
            temporal_events=self.temporal_events,
            relational_facts=self.relational_facts,
            policy_rules=self.policy_rules,
        )
