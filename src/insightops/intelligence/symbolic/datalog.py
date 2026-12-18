"""Temporal precedence, bottom-up fixed-point Datalog, NetworkX projection, and policy checks."""

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any, Self

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.symbolic.fact_store import (
    FactStore,
    NumericFact,
    PolicyOperator,
    PolicyRule,
    RelationalFact,
    TemporalEvent,
)
from insightops.intelligence.symbolic.models import (
    CounterexampleWitness,
    VerificationFinding,
    VerificationLayer,
    VerificationSeverity,
)

CAUSAL_PREDICATES: frozenset[str] = frozenset({"CAUSES", "TRIGGERS", "LEADS_TO", "PRECEDES"})


def _is_variable(term: str) -> bool:
    return term.startswith("?") and len(term) > 1


def _dedup_evidence(*collections: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    seen: set[str] = set()
    out: list[EvidenceRef] = []
    for refs in collections:
        for ref in refs:
            key = str(ref.id)
            if key not in seen:
                seen.add(key)
                out.append(ref)
    return tuple(out)


class CausalLink(BaseModel):
    """Explicit causal claim linking a cause TemporalEvent ID to an effect TemporalEvent ID."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cause_event_id: str = Field(min_length=1, max_length=256)
    effect_event_id: str = Field(min_length=1, max_length=256)
    relation: str = Field(default="CAUSES", min_length=1, max_length=128)
    evidence: tuple[EvidenceRef, ...] = ()


class DatalogAtom(BaseModel):
    """Datalog predicate atom `(predicate, (term1, term2, ...))` with `?var` variables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predicate: str = Field(min_length=1, max_length=128)
    terms: tuple[str, ...] = Field(min_length=1)


class DatalogRule(BaseModel):
    """Range-restricted Horn clause `head :- body_1, ..., body_k` guaranteeing termination."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=256)
    head: DatalogAtom
    body: tuple[DatalogAtom, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_range_restriction(self) -> Self:
        head_vars = {term for term in self.head.terms if _is_variable(term)}
        body_vars = {term for atom in self.body for term in atom.terms if _is_variable(term)}
        unsafe = head_vars - body_vars
        if unsafe:
            raise ValueError(
                f"DatalogRule '{self.name}' is not range-restricted; "
                f"head variables missing from body: {sorted(unsafe)}"
            )
        return self


class DerivedFact(BaseModel):
    """Ground fact inferred by bottom-up Datalog evaluation with rule provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predicate: str
    terms: tuple[str, ...]
    rule_name: str
    source_fact_ids: tuple[str, ...] = ()


class DatalogEvaluationResult(BaseModel):
    """Result of fixed-point Datalog evaluation including derived facts and iteration count."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    iterations: int = Field(ge=1)
    converged: bool
    derived_facts: tuple[DerivedFact, ...] = ()


DEFAULT_CONFLICT_OF_INTEREST_RULES: tuple[DatalogRule, ...] = (
    DatalogRule(
        name="owns_implies_controls",
        head=DatalogAtom(predicate="CONTROLS", terms=("?a", "?b")),
        body=(DatalogAtom(predicate="OWNS", terms=("?a", "?b")),),
    ),
    DatalogRule(
        name="director_implies_controls",
        head=DatalogAtom(predicate="CONTROLS", terms=("?p", "?org")),
        body=(DatalogAtom(predicate="DIRECTOR_OF", terms=("?p", "?org")),),
    ),
    DatalogRule(
        name="subsidiary_implies_parent_controls",
        head=DatalogAtom(predicate="CONTROLS", terms=("?parent", "?child")),
        body=(DatalogAtom(predicate="SUBSIDIARY_OF", terms=("?child", "?parent")),),
    ),
    DatalogRule(
        name="controls_transitive",
        head=DatalogAtom(predicate="CONTROLS", terms=("?a", "?c")),
        body=(
            DatalogAtom(predicate="CONTROLS", terms=("?a", "?b")),
            DatalogAtom(predicate="CONTROLS", terms=("?b", "?c")),
        ),
    ),
    DatalogRule(
        name="contract_award_conflict_of_interest",
        head=DatalogAtom(predicate="CONFLICT_OF_INTEREST", terms=("?actor", "?vendor")),
        body=(
            DatalogAtom(predicate="AWARDS_CONTRACT_TO", terms=("?actor", "?vendor")),
            DatalogAtom(predicate="CONTROLS", terms=("?actor", "?vendor")),
        ),
    ),
)

DEFAULT_SUPPLY_CHAIN_RULES: tuple[DatalogRule, ...] = (
    DatalogRule(
        name="supplies_implies_impacts",
        head=DatalogAtom(predicate="IMPACTS", terms=("?a", "?b")),
        body=(DatalogAtom(predicate="SUPPLIES", terms=("?a", "?b")),),
    ),
    DatalogRule(
        name="causes_implies_impacts",
        head=DatalogAtom(predicate="IMPACTS", terms=("?a", "?b")),
        body=(DatalogAtom(predicate="CAUSES", terms=("?a", "?b")),),
    ),
    DatalogRule(
        name="impacts_transitive",
        head=DatalogAtom(predicate="IMPACTS", terms=("?a", "?c")),
        body=(
            DatalogAtom(predicate="IMPACTS", terms=("?a", "?b")),
            DatalogAtom(predicate="IMPACTS", terms=("?b", "?c")),
        ),
    ),
    DatalogRule(
        name="disruption_propagates_supply_chain_risk",
        head=DatalogAtom(predicate="SUPPLY_CHAIN_RISK", terms=("?a", "?target")),
        body=(
            DatalogAtom(predicate="DISRUPTED_BY", terms=("?a", "?incident")),
            DatalogAtom(predicate="IMPACTS", terms=("?a", "?target")),
        ),
    ),
    DatalogRule(
        name="has_disruption_propagates_supply_chain_risk",
        head=DatalogAtom(predicate="SUPPLY_CHAIN_RISK", terms=("?a", "?target")),
        body=(
            DatalogAtom(predicate="HAS_DISRUPTION", terms=("?a", "?incident")),
            DatalogAtom(predicate="IMPACTS", terms=("?a", "?target")),
        ),
    ),
)

_TS_COL_HINTS: tuple[str, ...] = (
    "occurred_at",
    "timestamp",
    "event_time",
    "event_date",
    "occurred",
    "date",
    "created_at",
    "started_at",
)
_EVENT_ID_COL_HINTS: tuple[str, ...] = ("event_id", "incident_id", "code", "id")
_EVENT_LABEL_COL_HINTS: tuple[str, ...] = ("label", "event_name", "name", "title", "description")
_EVENT_ENTITY_COL_HINTS: tuple[str, ...] = ("entity", "system", "region", "organization", "service")


def _parse_iso_datetime(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
    if isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day, tzinfo=UTC)
    if not isinstance(raw, str):
        return None
    text_val = raw.strip()
    if len(text_val) < 10 or not (text_val[0:4].isdigit() and text_val[4] == "-"):
        return None
    normalized = text_val[:-1] + "+00:00" if text_val.endswith("Z") else text_val
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def infer_temporal_events_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    evidence: Sequence[EvidenceRef],
) -> list[TemporalEvent]:
    """Deterministically infer grounded TemporalEvents from arbitrary timestamped SQL rows."""
    ev_tuple = tuple(evidence)
    if not rows or not ev_tuple:
        return []

    sample = rows[0]
    cols = list(sample.keys())
    ts_col: str | None = None
    for col in cols:
        if any(h in col.lower() for h in _TS_COL_HINTS) and _parse_iso_datetime(sample.get(col)):
            ts_col = col
            break
    if ts_col is None:
        for col in cols:
            if _parse_iso_datetime(sample.get(col)) is not None:
                ts_col = col
                break
    if ts_col is None:
        return []

    id_col = next((c for c in cols if any(h == c.lower() for h in _EVENT_ID_COL_HINTS)), None)
    if id_col is None:
        id_col = next((c for c in cols if any(h in c.lower() for h in _EVENT_ID_COL_HINTS)), None)
    label_col = next(
        (c for c in cols if c != ts_col and any(h in c.lower() for h in _EVENT_LABEL_COL_HINTS)),
        None,
    )
    entity_col = next(
        (c for c in cols if c != ts_col and any(h in c.lower() for h in _EVENT_ENTITY_COL_HINTS)),
        None,
    )
    if id_col is None and label_col is None:
        return []

    events: list[TemporalEvent] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        occurred_at = _parse_iso_datetime(row.get(ts_col))
        if occurred_at is None:
            continue
        raw_id = str(row.get(id_col, "")).strip() if id_col else ""
        raw_label = str(row.get(label_col, "")).strip() if label_col else ""
        event_id = raw_id or raw_label or f"row_event_{idx}"
        label = raw_label or raw_id or event_id
        if event_id in seen_ids:
            continue
        seen_ids.add(event_id)
        raw_entity = str(row.get(entity_col, "")).strip() if entity_col else ""
        events.append(
            TemporalEvent(
                event_id=event_id,
                label=label,
                entity=raw_entity or "global",
                occurred_at=occurred_at,
                evidence=ev_tuple,
            )
        )
    return events


def _resolve_event(fact_store: FactStore, ref: str) -> TemporalEvent | None:
    """Resolve a TemporalEvent by exact event_id, case-insensitive event_id, or label."""
    direct = fact_store.get_event(ref)
    if direct is not None:
        return direct
    target = ref.strip().lower()
    if not target:
        return None
    for ev in fact_store.temporal_events:
        if ev.event_id.strip().lower() == target or ev.label.strip().lower() == target:
            return ev
    return None


def _match_atom(
    atom: DatalogAtom,
    facts: Iterable[tuple[str, tuple[str, ...], tuple[str, ...]]],
    bindings: dict[str, str],
) -> list[tuple[dict[str, str], tuple[str, ...]]]:
    matches: list[tuple[dict[str, str], tuple[str, ...]]] = []
    arity = len(atom.terms)
    for pred, terms, prov in facts:
        if pred != atom.predicate or len(terms) != arity:
            continue
        next_bindings = dict(bindings)
        ok = True
        for pattern_term, ground_term in zip(atom.terms, terms, strict=True):
            if _is_variable(pattern_term):
                bound = next_bindings.get(pattern_term)
                if bound is None:
                    next_bindings[pattern_term] = ground_term
                elif bound != ground_term:
                    ok = False
                    break
            elif pattern_term != ground_term:
                ok = False
                break
        if ok:
            matches.append((next_bindings, prov))
    return matches


def _evaluate_rule(
    rule: DatalogRule,
    known_facts: dict[tuple[str, tuple[str, ...]], tuple[str, ...]],
) -> list[tuple[tuple[str, tuple[str, ...]], tuple[str, ...]]]:
    fact_list = [(pred, terms, prov) for (pred, terms), prov in known_facts.items()]
    frontier: list[tuple[dict[str, str], tuple[str, ...]]] = [({}, ())]

    for body_atom in rule.body:
        next_frontier: list[tuple[dict[str, str], tuple[str, ...]]] = []
        for bindings, acc_prov in frontier:
            for updated_bindings, atom_prov in _match_atom(body_atom, fact_list, bindings):
                merged_prov = tuple(sorted(set(acc_prov).union(atom_prov)))
                next_frontier.append((updated_bindings, merged_prov))
        frontier = next_frontier
        if not frontier:
            return []

    produced: list[tuple[tuple[str, tuple[str, ...]], tuple[str, ...]]] = []
    for bindings, prov in frontier:
        head_terms = tuple(bindings[t] if _is_variable(t) else t for t in rule.head.terms)
        produced.append(((rule.head.predicate, head_terms), prov))
    return produced


def _check_policy_condition(
    observed: float,
    operator: PolicyOperator,
    threshold: float,
    *,
    epsilon: float = 1e-6,
) -> bool:
    if operator == PolicyOperator.LE:
        return observed <= threshold + epsilon
    if operator == PolicyOperator.LT:
        return observed < threshold - epsilon
    if operator == PolicyOperator.GE:
        return observed >= threshold - epsilon
    if operator == PolicyOperator.GT:
        return observed > threshold + epsilon
    return abs(observed - threshold) <= epsilon


class TemporalAndDatalogVerifier:
    """Deterministic verifier for causal precedence, Datalog closure, NetworkX paths, and rules."""

    def __init__(self, *, max_iterations: int = 100, policy_epsilon: float = 1e-6) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self._max_iterations = max_iterations
        self._policy_epsilon = policy_epsilon

    def verify_temporal_precedence(
        self,
        fact_store: FactStore,
        causal_links: Sequence[CausalLink] = (),
    ) -> list[VerificationFinding]:
        """Verify `t_cause <= t_effect` for explicit links and FactStore causal relations."""
        links: list[CausalLink] = list(causal_links)
        seen_pairs: set[tuple[str, str, str]] = {
            (link.cause_event_id, link.effect_event_id, link.relation) for link in links
        }

        for rel in fact_store.relational_facts:
            if rel.predicate.upper() not in CAUSAL_PREDICATES:
                continue
            cause_ev = _resolve_event(fact_store, rel.subject)
            effect_ev = _resolve_event(fact_store, rel.target)
            if cause_ev is not None and effect_ev is not None:
                key = (cause_ev.event_id, effect_ev.event_id, rel.predicate)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    links.append(
                        CausalLink(
                            cause_event_id=cause_ev.event_id,
                            effect_event_id=effect_ev.event_id,
                            relation=rel.predicate,
                            evidence=rel.evidence,
                        )
                    )

        findings: list[VerificationFinding] = []
        for link in links:
            cause = _resolve_event(fact_store, link.cause_event_id)
            effect = _resolve_event(fact_store, link.effect_event_id)
            if cause is None or effect is None:
                missing_id = link.cause_event_id if cause is None else link.effect_event_id
                repair_hint = (
                    f"TemporalEvent '{missing_id}' referenced by causal link "
                    f"({link.cause_event_id} -{link.relation}-> {link.effect_event_id}) "
                    "is missing from FactStore; retrieve timestamped evidence first."
                )
                witness = CounterexampleWitness(
                    layer=VerificationLayer.TEMPORAL,
                    rule_name="temporal_event_missing",
                    explanation=repair_hint,
                    conflicting_ids=(link.cause_event_id, link.effect_event_id),
                    evidence=link.evidence,
                    repair_hint=repair_hint,
                )
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.TEMPORAL,
                        rule_name="temporal_event_missing",
                        passed=False,
                        severity=VerificationSeverity.VIOLATION,
                        summary=repair_hint,
                        details={"missing_event_id": missing_id},
                        evidence=link.evidence,
                        counterexample=witness,
                        repair_hint=repair_hint,
                    )
                )
                continue

            combined_evidence = _dedup_evidence(cause.evidence, effect.evidence, link.evidence)
            if cause.occurred_at <= effect.occurred_at:
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.TEMPORAL,
                        rule_name="temporal_causal_precedence",
                        passed=True,
                        severity=VerificationSeverity.INFO,
                        summary=(
                            f"Temporal precedence verified: '{cause.label}' "
                            f"({cause.occurred_at.isoformat()}) <= '{effect.label}' "
                            f"({effect.occurred_at.isoformat()})."
                        ),
                        details={
                            "cause_event_id": cause.event_id,
                            "effect_event_id": effect.event_id,
                            "lag_seconds": round(
                                (effect.occurred_at - cause.occurred_at).total_seconds(), 3
                            ),
                        },
                        evidence=combined_evidence,
                    )
                )
            else:
                inversion_seconds = round(
                    (cause.occurred_at - effect.occurred_at).total_seconds(), 3
                )
                repair_hint = (
                    f"Reject causal link '{cause.label}' -> '{effect.label}': cause occurred "
                    f"{inversion_seconds:.1f}s AFTER the effect "
                    f"({cause.occurred_at.isoformat()} > {effect.occurred_at.isoformat()}). "
                    "Investigate earlier upstream triggers."
                )
                witness = CounterexampleWitness(
                    layer=VerificationLayer.TEMPORAL,
                    rule_name="temporal_causal_precedence",
                    explanation=(
                        f"Temporal inversion detected: '{cause.label}' "
                        f"({cause.occurred_at.isoformat()}) cannot cause '{effect.label}' "
                        f"({effect.occurred_at.isoformat()}); cause is {inversion_seconds:.1f}s "
                        "later than effect."
                    ),
                    conflicting_ids=(cause.event_id, effect.event_id),
                    expected={"constraint": "t_cause <= t_effect"},
                    observed={
                        "cause_event_id": cause.event_id,
                        "cause_occurred_at": cause.occurred_at.isoformat(),
                        "effect_event_id": effect.event_id,
                        "effect_occurred_at": effect.occurred_at.isoformat(),
                        "inversion_seconds": inversion_seconds,
                    },
                    evidence=combined_evidence,
                    repair_hint=repair_hint,
                )
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.TEMPORAL,
                        rule_name="temporal_causal_precedence",
                        passed=False,
                        severity=VerificationSeverity.VIOLATION,
                        summary=witness.explanation,
                        details=witness.observed,
                        evidence=combined_evidence,
                        counterexample=witness,
                        repair_hint=repair_hint,
                    )
                )
        return findings

    def evaluate_datalog(
        self,
        fact_store: FactStore,
        rules: Sequence[DatalogRule],
    ) -> DatalogEvaluationResult:
        """Execute bottom-up fixed-point Datalog evaluation over RelationalFacts."""
        known: dict[tuple[str, tuple[str, ...]], tuple[str, ...]] = {}
        for rel in fact_store.relational_facts:
            key = (rel.predicate, (rel.subject, rel.target))
            existing_prov = known.get(key, ())
            known[key] = tuple(sorted(set(existing_prov).union({rel.fact_id})))

        derived: list[DerivedFact] = []
        derived_keys: set[tuple[str, tuple[str, ...]]] = set()
        converged = False
        iterations = 0

        for step in range(1, self._max_iterations + 1):
            iterations = step
            added_this_round = False
            for rule in rules:
                for fact_key, provenance in _evaluate_rule(rule, known):
                    if fact_key not in derived_keys:
                        derived_keys.add(fact_key)
                        derived.append(
                            DerivedFact(
                                predicate=fact_key[0],
                                terms=fact_key[1],
                                rule_name=rule.name,
                                source_fact_ids=provenance,
                            )
                        )
                        added_this_round = True
                    if fact_key not in known:
                        known[fact_key] = provenance
                        added_this_round = True
            if not added_this_round:
                converged = True
                break

        return DatalogEvaluationResult(
            iterations=max(1, iterations),
            converged=converged,
            derived_facts=tuple(derived),
        )

    def verify_datalog_rules(
        self,
        fact_store: FactStore,
        rules: Sequence[DatalogRule],
        *,
        flag_predicates: Sequence[str] = ("CONFLICT_OF_INTEREST",),
    ) -> tuple[DatalogEvaluationResult, list[VerificationFinding]]:
        """Run Datalog closure and emit violations for any derived alert predicates."""
        evaluation = self.evaluate_datalog(fact_store, rules)
        flag_set = set(flag_predicates)
        rel_by_id: dict[str, RelationalFact] = {
            rel.fact_id: rel for rel in fact_store.relational_facts
        }
        findings: list[VerificationFinding] = []

        flagged = [fact for fact in evaluation.derived_facts if fact.predicate in flag_set]
        if not flagged:
            findings.append(
                VerificationFinding(
                    layer=VerificationLayer.DATALOG,
                    rule_name="datalog_relational_closure",
                    passed=True,
                    severity=VerificationSeverity.INFO,
                    summary=(
                        f"Datalog closure converged in {evaluation.iterations} iteration(s) "
                        f"with {len(evaluation.derived_facts)} derived fact(s) and 0 flagged "
                        f"violations."
                    ),
                    details={
                        "iterations": evaluation.iterations,
                        "converged": evaluation.converged,
                        "derived_count": len(evaluation.derived_facts),
                    },
                )
            )
            return evaluation, findings

        for item in flagged:
            evidence = _dedup_evidence(
                *(rel_by_id[fid].evidence for fid in item.source_fact_ids if fid in rel_by_id)
            )
            terms_str = ", ".join(item.terms)
            repair_hint = (
                f"Flagged relational derivation {item.predicate}({terms_str}) via rule "
                f"'{item.rule_name}' from base facts {list(item.source_fact_ids)}. "
                "Escalate for compliance audit or exclude conflicted actor from approval chain."
            )
            witness = CounterexampleWitness(
                layer=VerificationLayer.DATALOG,
                rule_name=f"datalog_{item.predicate.lower()}",
                explanation=(
                    f"Derived relational violation {item.predicate}({terms_str}) "
                    f"via Datalog rule '{item.rule_name}'."
                ),
                conflicting_ids=item.source_fact_ids,
                expected={"predicate": f"no {item.predicate} derivation"},
                observed={
                    "predicate": item.predicate,
                    "terms": list(item.terms),
                    "rule_name": item.rule_name,
                    "source_fact_ids": list(item.source_fact_ids),
                },
                evidence=evidence,
                repair_hint=repair_hint,
            )
            findings.append(
                VerificationFinding(
                    layer=VerificationLayer.DATALOG,
                    rule_name=f"datalog_{item.predicate.lower()}",
                    passed=False,
                    severity=VerificationSeverity.VIOLATION,
                    summary=witness.explanation,
                    details=witness.observed,
                    evidence=evidence,
                    counterexample=witness,
                    repair_hint=repair_hint,
                )
            )

        return evaluation, findings

    def project_to_networkx(
        self,
        fact_store: FactStore,
        *,
        derived_facts: Sequence[DerivedFact] = (),
        predicates: Sequence[str] | None = None,
    ) -> Any:
        """Project grounded and derived binary facts into an in-memory NetworkX DiGraph."""
        allowed = set(predicates) if predicates is not None else None
        graph: Any = nx.DiGraph()

        for rel in fact_store.relational_facts:
            if allowed is not None and rel.predicate not in allowed:
                continue
            graph.add_edge(
                rel.subject,
                rel.target,
                predicate=rel.predicate,
                fact_id=rel.fact_id,
                derived=False,
            )

        for df in derived_facts:
            if len(df.terms) != 2:
                continue
            if allowed is not None and df.predicate not in allowed:
                continue
            if not graph.has_edge(df.terms[0], df.terms[1]):
                graph.add_edge(
                    df.terms[0],
                    df.terms[1],
                    predicate=df.predicate,
                    rule_name=df.rule_name,
                    derived=True,
                )

        return graph

    def find_impact_paths(
        self,
        graph: Any,
        source: str,
        target: str,
        *,
        cutoff: int = 8,
    ) -> list[list[str]]:
        """Return deterministic sorted simple paths from `source` to `target` in the KG subgraph."""
        if source not in graph or target not in graph:
            return []
        paths = [list(path) for path in nx.all_simple_paths(graph, source, target, cutoff=cutoff)]
        paths.sort(key=lambda p: (len(p), p))
        return paths

    def verify_policies(self, fact_store: FactStore) -> list[VerificationFinding]:
        """Evaluate every PolicyRule against matching NumericFacts in FactStore."""
        findings: list[VerificationFinding] = []
        for rule in fact_store.policy_rules:
            matching_facts = self._match_policy_facts(fact_store, rule)
            for fact in matching_facts:
                compliant = _check_policy_condition(
                    fact.value,
                    rule.operator,
                    rule.threshold,
                    epsilon=self._policy_epsilon,
                )
                combined_evidence = _dedup_evidence(rule.evidence, fact.evidence)
                if compliant:
                    findings.append(
                        VerificationFinding(
                            layer=VerificationLayer.POLICY,
                            rule_name=f"policy_{rule.rule_id}",
                            passed=True,
                            severity=VerificationSeverity.INFO,
                            summary=(
                                f"Policy '{rule.name}' satisfied for {fact.entity} "
                                f"({fact.period}): {fact.metric}={fact.value} "
                                f"{rule.operator.value} {rule.threshold}"
                            ),
                            details={
                                "rule_id": rule.rule_id,
                                "fact_id": fact.fact_id,
                                "observed": fact.value,
                                "threshold": rule.threshold,
                                "operator": rule.operator.value,
                            },
                            evidence=combined_evidence,
                        )
                    )
                else:
                    delta = round(fact.value - rule.threshold, 6)
                    repair_hint = (
                        f"Policy violation on '{rule.name}' ({rule.rule_id}): "
                        f"{fact.entity} ({fact.period}) reported {fact.metric}={fact.value} "
                        f"{fact.unit}, violating required condition "
                        f"`{fact.metric} {rule.operator.value} {rule.threshold}` "
                        f"(delta={delta:+.4f})."
                    )
                    witness = CounterexampleWitness(
                        layer=VerificationLayer.POLICY,
                        rule_name=f"policy_{rule.rule_id}",
                        explanation=repair_hint,
                        conflicting_ids=(rule.rule_id, fact.fact_id),
                        expected={
                            "condition": f"{rule.metric} {rule.operator.value} {rule.threshold}"
                        },
                        observed={
                            "entity": fact.entity,
                            "period": fact.period,
                            "metric": fact.metric,
                            "value": fact.value,
                            "unit": fact.unit,
                            "delta_from_threshold": delta,
                        },
                        evidence=combined_evidence,
                        repair_hint=repair_hint,
                    )
                    findings.append(
                        VerificationFinding(
                            layer=VerificationLayer.POLICY,
                            rule_name=f"policy_{rule.rule_id}",
                            passed=False,
                            severity=VerificationSeverity.VIOLATION,
                            summary=witness.explanation,
                            details=witness.observed,
                            evidence=combined_evidence,
                            counterexample=witness,
                            repair_hint=repair_hint,
                        )
                    )
        return findings

    def _match_policy_facts(
        self,
        fact_store: FactStore,
        rule: PolicyRule,
    ) -> list[NumericFact]:
        return fact_store.query_numeric(
            metric=rule.metric,
            entity=rule.entity_scope,
            period=rule.period_scope,
        )
