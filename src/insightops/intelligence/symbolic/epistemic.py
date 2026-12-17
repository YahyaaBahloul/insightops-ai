"""Epistemic grounding completeness and cross-source contradiction witness detector."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from uuid import NAMESPACE_URL, UUID, uuid5

from insightops.domain.epistemic import Claim, ContradictionWitness, EpistemicStatus, Hypothesis
from insightops.domain.evidence import EvidenceRef
from insightops.intelligence.symbolic.fact_store import (
    FactStore,
    NumericFact,
    PolicyOperator,
    RelationalFact,
)
from insightops.intelligence.symbolic.models import (
    CounterexampleWitness,
    VerificationFinding,
    VerificationLayer,
    VerificationSeverity,
)

DEFAULT_FUNCTIONAL_PREDICATES: frozenset[str] = frozenset(
    {
        "CONTRACT_TYPE",
        "ELIGIBILITY",
        "STATUS",
        "REGION",
        "APPROVAL_STATUS",
        "PRIMARY_DRIVER",
    }
)


def _fact_claim_uuid(fact_id: str, claim_links: Mapping[str, UUID] | None) -> UUID:
    if claim_links is not None and fact_id in claim_links:
        return claim_links[fact_id]
    return uuid5(NAMESPACE_URL, f"insightops:fact:{fact_id}")


def _source_signature(evidence: Sequence[EvidenceRef]) -> frozenset[tuple[str, str]]:
    return frozenset((ref.source_type.value, ref.source_id) for ref in evidence)


def _source_types(evidence: Sequence[EvidenceRef]) -> frozenset[str]:
    return frozenset(ref.source_type.value for ref in evidence)


def _policy_violated(
    observed: float,
    operator: PolicyOperator,
    threshold: float,
    *,
    epsilon: float = 1e-6,
) -> bool:
    if operator == PolicyOperator.LE:
        return observed > threshold + epsilon
    if operator == PolicyOperator.LT:
        return observed >= threshold - epsilon
    if operator == PolicyOperator.GE:
        return observed < threshold - epsilon
    if operator == PolicyOperator.GT:
        return observed <= threshold + epsilon
    return abs(observed - threshold) > epsilon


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


class EpistemicVerifier:
    """Enforces EvidenceRef grounding completeness and emits ContradictionWitness objects."""

    def __init__(
        self,
        *,
        numeric_tolerance: float = 1e-4,
        relative_tolerance: float = 1e-3,
        functional_predicates: frozenset[str] = DEFAULT_FUNCTIONAL_PREDICATES,
    ) -> None:
        self._numeric_tolerance = numeric_tolerance
        self._relative_tolerance = relative_tolerance
        self._functional_predicates = functional_predicates

    def verify_grounding(
        self,
        claims: Sequence[Claim] = (),
        hypotheses: Sequence[Hypothesis] = (),
    ) -> list[VerificationFinding]:
        """Reject any Claim or Hypothesis lacking validated EvidenceRef provenance."""
        findings: list[VerificationFinding] = []

        for claim in claims:
            if len(claim.evidence) == 0:
                repair_hint = (
                    f"Claim '{claim.statement[:120]}' has zero EvidenceRef citations. "
                    "Attach at least one SQL, Document, or KG EvidenceRef or emit "
                    f"{EpistemicStatus.INSUFFICIENT_EVIDENCE.value}."
                )
                witness = CounterexampleWitness(
                    layer=VerificationLayer.EPISTEMIC,
                    rule_name="epistemic_ungrounded_claim",
                    explanation=(
                        f"UNGROUNDED_CLAIM: Claim {claim.id} ('{claim.statement[:120]}') "
                        "lacks any EvidenceRef provenance."
                    ),
                    conflicting_ids=(str(claim.id),),
                    expected={"min_evidence_refs": 1},
                    observed={"evidence_count": 0, "status": claim.status.value},
                    repair_hint=repair_hint,
                )
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_ungrounded_claim",
                        passed=False,
                        severity=VerificationSeverity.VIOLATION,
                        summary=witness.explanation,
                        details=witness.observed,
                        counterexample=witness,
                        repair_hint=repair_hint,
                    )
                )
            else:
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_claim_grounding",
                        passed=True,
                        severity=VerificationSeverity.INFO,
                        summary=(
                            f"Claim {claim.id} grounded with {len(claim.evidence)} "
                            "validated EvidenceRef(s)."
                        ),
                        details={"claim_id": str(claim.id), "evidence_count": len(claim.evidence)},
                        evidence=claim.evidence,
                    )
                )

        for hypothesis in hypotheses:
            grounded_support = [c for c in hypothesis.supporting_claims if len(c.evidence) > 0]
            if not grounded_support:
                repair_hint = (
                    f"Hypothesis '{hypothesis.title}' has no grounded supporting claims. "
                    "Retrieve supporting SQL/document/KG evidence or terminate with "
                    f"{EpistemicStatus.INSUFFICIENT_EVIDENCE.value}."
                )
                witness = CounterexampleWitness(
                    layer=VerificationLayer.EPISTEMIC,
                    rule_name="epistemic_ungrounded_hypothesis",
                    explanation=(
                        f"INSUFFICIENT_EVIDENCE: Hypothesis {hypothesis.id} "
                        f"('{hypothesis.title}') has 0 grounded supporting claims."
                    ),
                    conflicting_ids=(str(hypothesis.id),),
                    expected={"grounded_supporting_claims": ">= 1"},
                    observed={
                        "supporting_claim_count": len(hypothesis.supporting_claims),
                        "grounded_supporting_count": 0,
                    },
                    repair_hint=repair_hint,
                )
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_ungrounded_hypothesis",
                        passed=False,
                        severity=VerificationSeverity.VIOLATION,
                        summary=witness.explanation,
                        details=witness.observed,
                        counterexample=witness,
                        repair_hint=repair_hint,
                    )
                )
            else:
                all_ev = _dedup_evidence(*(c.evidence for c in grounded_support))
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_hypothesis_grounding",
                        passed=True,
                        severity=VerificationSeverity.INFO,
                        summary=(
                            f"Hypothesis '{hypothesis.title}' backed by "
                            f"{len(grounded_support)} grounded claim(s)."
                        ),
                        details={
                            "hypothesis_id": str(hypothesis.id),
                            "grounded_supporting_count": len(grounded_support),
                        },
                        evidence=all_ev,
                    )
                )

        return findings

    def detect_contradictions(
        self,
        fact_store: FactStore,
        *,
        claim_links: Mapping[str, UUID] | None = None,
    ) -> tuple[list[ContradictionWitness], list[VerificationFinding]]:
        """Detect cross-source numerical and categorical conflicts in FactStore."""
        contradictions: list[ContradictionWitness] = []
        findings: list[VerificationFinding] = []

        # 1. Cross-source numeric contradictions on identical (metric, entity, period)
        numeric_groups: dict[tuple[str, str, str], list[NumericFact]] = defaultdict(list)
        for nf in fact_store.numeric_facts:
            numeric_groups[(nf.metric.lower(), nf.entity, nf.period)].append(nf)

        for (metric, entity, period), group in sorted(numeric_groups.items()):
            if len(group) < 2:
                continue
            for idx_a in range(len(group)):
                for idx_b in range(idx_a + 1, len(group)):
                    fact_a = group[idx_a]
                    fact_b = group[idx_b]
                    if _source_signature(fact_a.evidence) == _source_signature(fact_b.evidence):
                        continue
                    tol = max(
                        self._numeric_tolerance,
                        self._relative_tolerance * max(abs(fact_a.value), abs(fact_b.value)),
                    )
                    diff = abs(fact_a.value - fact_b.value)
                    if diff <= tol:
                        continue

                    combined_ev = _dedup_evidence(fact_a.evidence, fact_b.evidence)
                    src_a = f"{fact_a.evidence[0].source_type.value}:{fact_a.evidence[0].source_id}"
                    src_b = f"{fact_b.evidence[0].source_type.value}:{fact_b.evidence[0].source_id}"
                    explanation = (
                        f"Cross-source numeric contradiction for {entity} ({period}) '{metric}': "
                        f"{src_a} reports {fact_a.value} {fact_a.unit} ({fact_a.fact_id}), "
                        f"whereas {src_b} reports {fact_b.value} {fact_b.unit} ({fact_b.fact_id}); "
                        f"absolute discrepancy={diff:.4f}."
                    )
                    witness = ContradictionWitness(
                        claim_a_id=_fact_claim_uuid(fact_a.fact_id, claim_links),
                        claim_b_id=_fact_claim_uuid(fact_b.fact_id, claim_links),
                        rule_name="epistemic_cross_source_numeric_contradiction",
                        explanation=explanation,
                        conflicting_evidence=combined_ev,
                    )
                    contradictions.append(witness)

                    repair_hint = (
                        f"Reconcile conflicting sources ({src_a} vs {src_b}) for "
                        f"{entity} ({period}) '{metric}' before finalizing conclusions; "
                        "verify authoritative system-of-record timestamps and units."
                    )
                    ce = CounterexampleWitness(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_cross_source_numeric_contradiction",
                        explanation=explanation,
                        conflicting_ids=(fact_a.fact_id, fact_b.fact_id),
                        expected={"consistent_value": "sources agree within tolerance"},
                        observed={
                            fact_a.fact_id: {"source": src_a, "value": fact_a.value},
                            fact_b.fact_id: {"source": src_b, "value": fact_b.value},
                            "discrepancy": round(diff, 6),
                        },
                        evidence=combined_ev,
                        repair_hint=repair_hint,
                    )
                    findings.append(
                        VerificationFinding(
                            layer=VerificationLayer.EPISTEMIC,
                            rule_name="epistemic_cross_source_numeric_contradiction",
                            passed=False,
                            severity=VerificationSeverity.VIOLATION,
                            summary=explanation,
                            details=ce.observed,
                            evidence=combined_ev,
                            counterexample=ce,
                            repair_hint=repair_hint,
                        )
                    )

        # 2. Cross-source categorical contradictions on functional predicates
        rel_groups: dict[tuple[str, str], list[RelationalFact]] = defaultdict(list)
        for rf in fact_store.relational_facts:
            is_functional = rf.predicate.upper() in self._functional_predicates or bool(
                rf.metadata.get("functional")
            )
            if is_functional:
                rel_groups[(rf.predicate.upper(), rf.subject)].append(rf)

        for (predicate, subject), rgroup in sorted(rel_groups.items()):
            if len(rgroup) < 2:
                continue
            for idx_a in range(len(rgroup)):
                for idx_b in range(idx_a + 1, len(rgroup)):
                    rf_a = rgroup[idx_a]
                    rf_b = rgroup[idx_b]
                    if rf_a.target.strip().lower() == rf_b.target.strip().lower():
                        continue
                    if _source_signature(rf_a.evidence) == _source_signature(rf_b.evidence):
                        continue

                    combined_ev = _dedup_evidence(rf_a.evidence, rf_b.evidence)
                    src_a = f"{rf_a.evidence[0].source_type.value}:{rf_a.evidence[0].source_id}"
                    src_b = f"{rf_b.evidence[0].source_type.value}:{rf_b.evidence[0].source_id}"
                    explanation = (
                        f"Cross-source categorical contradiction for {subject} '{predicate}': "
                        f"{src_a} asserts '{rf_a.target}' ({rf_a.fact_id}), whereas "
                        f"{src_b} asserts '{rf_b.target}' ({rf_b.fact_id})."
                    )
                    witness = ContradictionWitness(
                        claim_a_id=_fact_claim_uuid(rf_a.fact_id, claim_links),
                        claim_b_id=_fact_claim_uuid(rf_b.fact_id, claim_links),
                        rule_name="epistemic_cross_source_categorical_contradiction",
                        explanation=explanation,
                        conflicting_evidence=combined_ev,
                    )
                    contradictions.append(witness)

                    repair_hint = (
                        f"Reconcile conflicting {predicate} values for '{subject}' "
                        f"('{rf_a.target}' from {src_a} vs '{rf_b.target}' from {src_b}). "
                        "Emit CONTRADICTED status and cite both sources explicitly."
                    )
                    ce = CounterexampleWitness(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_cross_source_categorical_contradiction",
                        explanation=explanation,
                        conflicting_ids=(rf_a.fact_id, rf_b.fact_id),
                        expected={"consistent_target": "functional attribute must have 1 value"},
                        observed={
                            rf_a.fact_id: {"source": src_a, "target": rf_a.target},
                            rf_b.fact_id: {"source": src_b, "target": rf_b.target},
                        },
                        evidence=combined_ev,
                        repair_hint=repair_hint,
                    )
                    findings.append(
                        VerificationFinding(
                            layer=VerificationLayer.EPISTEMIC,
                            rule_name="epistemic_cross_source_categorical_contradiction",
                            passed=False,
                            severity=VerificationSeverity.VIOLATION,
                            summary=explanation,
                            details=ce.observed,
                            evidence=combined_ev,
                            counterexample=ce,
                            repair_hint=repair_hint,
                        )
                    )

        # 3. Cross-modality numeric-vs-policy contradictions (e.g. SQL ledger vs PDF policy cap)
        for rule in fact_store.policy_rules:
            rule_types = _source_types(rule.evidence)
            for nf in fact_store.numeric_facts:
                if nf.metric.lower() != rule.metric.lower():
                    continue
                if rule.entity_scope is not None and nf.entity != rule.entity_scope:
                    continue
                if rule.period_scope is not None and nf.period != rule.period_scope:
                    continue
                if _source_types(nf.evidence) == rule_types:
                    continue
                if not _policy_violated(
                    nf.value,
                    rule.operator,
                    rule.threshold,
                    epsilon=self._numeric_tolerance,
                ):
                    continue

                combined_ev = _dedup_evidence(nf.evidence, rule.evidence)
                src_fact = f"{nf.evidence[0].source_type.value}:{nf.evidence[0].source_id}"
                src_rule = f"{rule.evidence[0].source_type.value}:{rule.evidence[0].source_id}"
                delta = round(nf.value - rule.threshold, 6)
                explanation = (
                    f"Cross-source policy contradiction for {nf.entity} ({nf.period}) "
                    f"'{nf.metric}': {src_fact} reports {nf.value} {nf.unit} ({nf.fact_id}), "
                    f"contradicting {src_rule} policy '{rule.name}' ({rule.rule_id}: "
                    f"{rule.metric} {rule.operator.value} {rule.threshold}; delta={delta:+.4f})."
                )
                witness = ContradictionWitness(
                    claim_a_id=_fact_claim_uuid(nf.fact_id, claim_links),
                    claim_b_id=_fact_claim_uuid(rule.rule_id, claim_links),
                    rule_name="epistemic_cross_source_policy_contradiction",
                    explanation=explanation,
                    conflicting_evidence=combined_ev,
                )
                contradictions.append(witness)

                repair_hint = (
                    f"Reconcile cross-source policy breach between {src_fact} "
                    f"({nf.metric}={nf.value}) and {src_rule} ({rule.metric} "
                    f"{rule.operator.value} {rule.threshold}). Emit CONTRADICTED status and "
                    "cite both sources explicitly."
                )
                ce = CounterexampleWitness(
                    layer=VerificationLayer.EPISTEMIC,
                    rule_name="epistemic_cross_source_policy_contradiction",
                    explanation=explanation,
                    conflicting_ids=(nf.fact_id, rule.rule_id),
                    expected={"condition": f"{rule.metric} {rule.operator.value} {rule.threshold}"},
                    observed={
                        nf.fact_id: {"source": src_fact, "value": nf.value},
                        rule.rule_id: {
                            "source": src_rule,
                            "operator": rule.operator.value,
                            "threshold": rule.threshold,
                        },
                        "delta": delta,
                    },
                    evidence=combined_ev,
                    repair_hint=repair_hint,
                )
                findings.append(
                    VerificationFinding(
                        layer=VerificationLayer.EPISTEMIC,
                        rule_name="epistemic_cross_source_policy_contradiction",
                        passed=False,
                        severity=VerificationSeverity.VIOLATION,
                        summary=explanation,
                        details=ce.observed,
                        evidence=combined_ev,
                        counterexample=ce,
                        repair_hint=repair_hint,
                    )
                )

        return contradictions, findings
