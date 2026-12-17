"""Unified SymbolicVerificationEngine ('Le Juge') orchestrating all 4 deterministic layers."""

from collections.abc import Mapping, Sequence
from uuid import UUID

from insightops.domain.epistemic import Claim, ContradictionWitness, EpistemicStatus, Hypothesis
from insightops.intelligence.symbolic.accounting import (
    AccountingVerifier,
    SegmentPeriodPerformance,
    SegmentVarianceCheck,
)
from insightops.intelligence.symbolic.datalog import (
    CausalLink,
    DatalogRule,
    TemporalAndDatalogVerifier,
)
from insightops.intelligence.symbolic.epistemic import EpistemicVerifier
from insightops.intelligence.symbolic.fact_store import FactStore
from insightops.intelligence.symbolic.models import (
    CounterexampleWitness,
    VerificationFinding,
    VerificationLayer,
    VerificationReport,
    VerificationSeverity,
)
from insightops.intelligence.symbolic.smt import (
    BoolConstraint,
    LinearConstraint,
    Z3ConstraintSolver,
)

_HARD_REFUTATION_LAYERS: frozenset[VerificationLayer] = frozenset(
    {
        VerificationLayer.ACCOUNTING,
        VerificationLayer.TEMPORAL,
        VerificationLayer.DATALOG,
        VerificationLayer.POLICY,
        VerificationLayer.SMT,
    }
)


class SymbolicVerificationEngine:
    """Zero-LLM deterministic verifier running accounting, Datalog, Z3 SMT, and epistemic checks."""

    def __init__(
        self,
        *,
        accounting: AccountingVerifier | None = None,
        temporal_datalog: TemporalAndDatalogVerifier | None = None,
        smt: Z3ConstraintSolver | None = None,
        epistemic: EpistemicVerifier | None = None,
    ) -> None:
        self._accounting = accounting or AccountingVerifier()
        self._temporal_datalog = temporal_datalog or TemporalAndDatalogVerifier()
        self._smt = smt or Z3ConstraintSolver()
        self._epistemic = epistemic or EpistemicVerifier()

    def verify(
        self,
        fact_store: FactStore,
        *,
        claims: Sequence[Claim] = (),
        hypotheses: Sequence[Hypothesis] = (),
        variance_checks: Sequence[SegmentVarianceCheck] = (),
        mix_shift_analyses: Sequence[tuple[str, Sequence[SegmentPeriodPerformance]]] = (),
        causal_links: Sequence[CausalLink] = (),
        datalog_rules: Sequence[DatalogRule] = (),
        flag_predicates: Sequence[str] = ("CONFLICT_OF_INTEREST",),
        smt_linear_constraints: Sequence[LinearConstraint] = (),
        smt_bool_constraints: Sequence[BoolConstraint] = (),
        run_smt_fact_store_check: bool = False,
        claim_links: Mapping[str, UUID] | None = None,
    ) -> VerificationReport:
        """Execute all configured symbolic checks and return a complete VerificationReport."""
        all_findings: list[VerificationFinding] = []
        contradictions: list[ContradictionWitness] = []

        # Layer 1: Accounting identities, variance conservation, and Simpson's paradox mix-shift
        all_findings.extend(self._accounting.verify_identities(fact_store))
        for vc in variance_checks:
            all_findings.append(self._accounting.verify_segment_variance_conservation(vc))
        for label, segments in mix_shift_analyses:
            decomp = self._accounting.analyze_mix_shift(label, segments)
            all_findings.append(decomp.finding)

        # Layer 2: Temporal precedence, bottom-up Datalog rules, and Policy compliance
        all_findings.extend(
            self._temporal_datalog.verify_temporal_precedence(fact_store, causal_links)
        )
        if datalog_rules:
            _, datalog_findings = self._temporal_datalog.verify_datalog_rules(
                fact_store,
                datalog_rules,
                flag_predicates=flag_predicates,
            )
            all_findings.extend(datalog_findings)
        all_findings.extend(self._temporal_datalog.verify_policies(fact_store))

        # Layer 3: Z3 SMT constraints & minimal UNSAT core extraction
        if smt_linear_constraints or smt_bool_constraints:
            smt_res = self._smt.verify(
                linear_constraints=smt_linear_constraints,
                bool_constraints=smt_bool_constraints,
                label="smt_constraints",
            )
            all_findings.append(smt_res.finding)
        if run_smt_fact_store_check and (fact_store.numeric_facts or fact_store.policy_rules):
            fs_smt_res = self._smt.verify_fact_store_policies(fact_store)
            all_findings.append(fs_smt_res.finding)

        # Layer 4: Epistemic grounding completeness & cross-source contradiction witnesses
        all_findings.extend(self._epistemic.verify_grounding(claims, hypotheses))
        detected_contradictions, contradiction_findings = self._epistemic.detect_contradictions(
            fact_store,
            claim_links=claim_links,
        )
        contradictions.extend(detected_contradictions)
        all_findings.extend(contradiction_findings)

        passed_checks = tuple(f for f in all_findings if f.passed)
        violations = tuple(
            f for f in all_findings if not f.passed and f.severity == VerificationSeverity.VIOLATION
        )
        warnings = tuple(
            f for f in all_findings if not f.passed and f.severity == VerificationSeverity.WARNING
        )

        counterexamples: list[CounterexampleWitness] = []
        repair_hints: list[str] = []
        seen_hints: set[str] = set()

        for finding in all_findings:
            if finding.counterexample is not None:
                counterexamples.append(finding.counterexample)
            if finding.repair_hint and finding.repair_hint not in seen_hints:
                seen_hints.add(finding.repair_hint)
                repair_hints.append(finding.repair_hint)

        overall_status = self._adjudicate_status(
            passed_checks=passed_checks,
            violations=violations,
            contradictions=contradictions,
        )

        return VerificationReport(
            overall_status=overall_status,
            passed_checks=passed_checks,
            violations=violations,
            warnings=warnings,
            contradictions=tuple(contradictions),
            counterexamples=tuple(counterexamples),
            repair_hints=tuple(repair_hints),
        )

    @staticmethod
    def _adjudicate_status(
        *,
        passed_checks: Sequence[VerificationFinding],
        violations: Sequence[VerificationFinding],
        contradictions: Sequence[ContradictionWitness],
    ) -> EpistemicStatus:
        if contradictions:
            return EpistemicStatus.CONTRADICTED
        if any(v.layer in _HARD_REFUTATION_LAYERS for v in violations):
            return EpistemicStatus.REFUTED
        if violations or not passed_checks:
            return EpistemicStatus.INSUFFICIENT_EVIDENCE
        return EpistemicStatus.VERIFIED
