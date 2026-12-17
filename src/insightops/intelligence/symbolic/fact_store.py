"""Typed evidence-backed FactStore for deterministic symbolic verification."""

from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceRef


def _require_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank")
    return stripped


def _require_tz_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime fields must be timezone-aware")
    return value


class PolicyOperator(StrEnum):
    """Comparison operator defining the compliant region of a PolicyRule."""

    LE = "<="
    LT = "<"
    GE = ">="
    GT = ">"
    EQ = "=="


class NumericFact(BaseModel):
    """Grounded quantitative fact bound to an entity, period, metric, and EvidenceRef."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str = Field(min_length=1, max_length=256)
    metric: str = Field(min_length=1, max_length=128)
    value: float
    entity: str = Field(min_length=1, max_length=256)
    period: str = Field(min_length=1, max_length=64)
    unit: str = Field(default="USD", min_length=1, max_length=64)
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("fact_id", "metric", "entity", "period", "unit")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, str(info.field_name))


class TemporalEvent(BaseModel):
    """Grounded timestamped event used for causal precedence verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1, max_length=256)
    label: str = Field(min_length=1, max_length=512)
    entity: str = Field(min_length=1, max_length=256)
    occurred_at: datetime
    ended_at: datetime | None = None
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("event_id", "label", "entity")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, str(info.field_name))

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)

    @field_validator("ended_at")
    @classmethod
    def _validate_ended_at(cls, value: datetime | None) -> datetime | None:
        return _require_tz_aware(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_interval(self) -> Self:
        if self.ended_at is not None and self.ended_at < self.occurred_at:
            raise ValueError("TemporalEvent requires ended_at >= occurred_at")
        return self


class RelationalFact(BaseModel):
    """Grounded binary relation `(predicate, subject, target)` for Datalog and KG checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fact_id: str = Field(min_length=1, max_length=256)
    predicate: str = Field(min_length=1, max_length=128)
    subject: str = Field(min_length=1, max_length=256)
    target: str = Field(min_length=1, max_length=256)
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("fact_id", "predicate", "subject", "target")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, str(info.field_name))


class PolicyRule(BaseModel):
    """Grounded compliance rule (e.g. commercial discount cap or public subsidy ceiling)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1, max_length=256)
    name: str = Field(min_length=1, max_length=256)
    metric: str = Field(min_length=1, max_length=128)
    operator: PolicyOperator
    threshold: float
    entity_scope: str | None = Field(default=None, min_length=1, max_length=256)
    period_scope: str | None = Field(default=None, min_length=1, max_length=64)
    description: str = Field(default="", max_length=2000)
    evidence: tuple[EvidenceRef, ...] = Field(min_length=1)

    @field_validator("rule_id", "name", "metric")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, str(info.field_name))


class FactStore:
    """In-memory deterministic registry of grounded numeric, temporal, relational, and rules."""

    def __init__(
        self,
        *,
        numeric_facts: Sequence[NumericFact] = (),
        temporal_events: Sequence[TemporalEvent] = (),
        relational_facts: Sequence[RelationalFact] = (),
        policy_rules: Sequence[PolicyRule] = (),
    ) -> None:
        self._numeric: dict[str, NumericFact] = {}
        self._events: dict[str, TemporalEvent] = {}
        self._relations: dict[str, RelationalFact] = {}
        self._policies: dict[str, PolicyRule] = {}

        for nf in numeric_facts:
            self.add_numeric(nf)
        for ev in temporal_events:
            self.add_event(ev)
        for rf in relational_facts:
            self.add_relation(rf)
        for pr in policy_rules:
            self.add_policy(pr)

    def add_numeric(self, fact: NumericFact) -> None:
        """Register a grounded NumericFact, rejecting duplicate fact_ids."""
        if fact.fact_id in self._numeric:
            raise ResourceValidationError(
                f"Duplicate NumericFact ID: {fact.fact_id}",
                details={"fact_id": fact.fact_id},
            )
        self._numeric[fact.fact_id] = fact

    def add_event(self, event: TemporalEvent) -> None:
        """Register a grounded TemporalEvent, rejecting duplicate event_ids."""
        if event.event_id in self._events:
            raise ResourceValidationError(
                f"Duplicate TemporalEvent ID: {event.event_id}",
                details={"event_id": event.event_id},
            )
        self._events[event.event_id] = event

    def add_relation(self, fact: RelationalFact) -> None:
        """Register a grounded RelationalFact, rejecting duplicate fact_ids."""
        if fact.fact_id in self._relations:
            raise ResourceValidationError(
                f"Duplicate RelationalFact ID: {fact.fact_id}",
                details={"fact_id": fact.fact_id},
            )
        self._relations[fact.fact_id] = fact

    def add_policy(self, rule: PolicyRule) -> None:
        """Register a grounded PolicyRule, rejecting duplicate rule_ids."""
        if rule.rule_id in self._policies:
            raise ResourceValidationError(
                f"Duplicate PolicyRule ID: {rule.rule_id}",
                details={"rule_id": rule.rule_id},
            )
        self._policies[rule.rule_id] = rule

    @property
    def numeric_facts(self) -> tuple[NumericFact, ...]:
        """Return all registered NumericFacts."""
        return tuple(self._numeric.values())

    @property
    def temporal_events(self) -> tuple[TemporalEvent, ...]:
        """Return all registered TemporalEvents."""
        return tuple(self._events.values())

    @property
    def relational_facts(self) -> tuple[RelationalFact, ...]:
        """Return all registered RelationalFacts."""
        return tuple(self._relations.values())

    @property
    def policy_rules(self) -> tuple[PolicyRule, ...]:
        """Return all registered PolicyRules."""
        return tuple(self._policies.values())

    def get_numeric(self, fact_id: str) -> NumericFact | None:
        """Lookup a NumericFact by ID."""
        return self._numeric.get(fact_id)

    def get_event(self, event_id: str) -> TemporalEvent | None:
        """Lookup a TemporalEvent by ID."""
        return self._events.get(event_id)

    def query_numeric(
        self,
        *,
        metric: str | None = None,
        entity: str | None = None,
        period: str | None = None,
    ) -> list[NumericFact]:
        """Filter NumericFacts by optional metric, entity, and period."""
        results: list[NumericFact] = []
        for fact in self._numeric.values():
            if metric is not None and fact.metric.lower() != metric.lower():
                continue
            if entity is not None and fact.entity != entity:
                continue
            if period is not None and fact.period != period:
                continue
            results.append(fact)
        return results

    def all_evidence(self) -> tuple[EvidenceRef, ...]:
        """Return deduplicated EvidenceRef objects across all stored facts."""
        seen: set[str] = set()
        collected: list[EvidenceRef] = []
        evidence_groups: tuple[tuple[EvidenceRef, ...], ...] = (
            *(f.evidence for f in self._numeric.values()),
            *(e.evidence for e in self._events.values()),
            *(r.evidence for r in self._relations.values()),
            *(p.evidence for p in self._policies.values()),
        )
        for refs in evidence_groups:
            for ref in refs:
                key = str(ref.id)
                if key not in seen:
                    seen.add(key)
                    collected.append(ref)
        return tuple(collected)
