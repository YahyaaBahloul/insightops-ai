"""Unit tests for Z3 SMT minimal UNSAT core, EpistemicVerifier, and SymbolicVerificationEngine."""

import pytest

from insightops.domain.epistemic import Claim, EpistemicStatus, Hypothesis
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.intelligence.symbolic import (
    DEFAULT_CONFLICT_OF_INTEREST_RULES,
    BoolConstraint,
    FactStore,
    LinearConstraint,
    LinearTerm,
    NumericFact,
    PolicyOperator,
    PolicyRule,
    RelationalFact,
    SegmentPeriodPerformance,
    SegmentVarianceCheck,
    SymbolicVerificationEngine,
    Z3ConstraintSolver,
)


def _sql_ev(source_id: str = "sql:dsn_registry") -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id=source_id,
        content_hash="d" * 64,
        row_digest="e" * 64,
    )


def _doc_ev(source_id: str = "doc:dossier.pdf", span: tuple[int, int] = (0, 35)) -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id=source_id,
        content_hash="f" * 64,
        page_number=1,
        char_start=span[0],
        char_end=span[1],
    )


def test_z3_solver_sat_and_minimal_unsat_core_linear_and_boolean() -> None:
    """Z3ConstraintSolver returns concrete models on SAT and minimal UNSAT cores on UNSAT."""
    solver = Z3ConstraintSolver()
    ev = (_doc_ev("doc:decree.pdf"),)

    # 1. SAT linear + boolean system
    sat_res = solver.verify(
        linear_constraints=[
            LinearConstraint(
                constraint_id="rev_eq",
                terms=(LinearTerm(var="revenue", coeff=1.0),),
                operator="==",
                rhs=100.0,
            ),
            LinearConstraint(
                constraint_id="cogs_eq",
                terms=(LinearTerm(var="cogs", coeff=1.0),),
                operator="==",
                rhs=62.5,
            ),
            LinearConstraint(
                constraint_id="gp_def",
                terms=(
                    LinearTerm(var="revenue", coeff=1.0),
                    LinearTerm(var="cogs", coeff=-1.0),
                    LinearTerm(var="gross_profit", coeff=-1.0),
                ),
                operator="==",
                rhs=0.0,
            ),
        ],
        bool_constraints=[
            BoolConstraint(
                constraint_id="is_cdi",
                kind="assert_true",
                variables=("contract_cdi",),
            ),
            BoolConstraint(
                constraint_id="cdi_implies_eligible",
                kind="implies",
                variables=("contract_cdi", "eligible"),
            ),
        ],
        label="sat_demo",
    )
    assert sat_res.status == "sat"
    assert sat_res.finding.passed is True
    assert sat_res.model_assignment["gross_profit"] == pytest.approx(37.5)
    assert sat_res.model_assignment["eligible"] is True

    # 2. UNSAT linear system with irrelevant constraints excluded from minimal core
    unsat_res = solver.verify(
        linear_constraints=[
            LinearConstraint(
                constraint_id="c_aid_claimed",
                terms=(LinearTerm(var="aid_eur", coeff=1.0),),
                operator="==",
                rhs=6500.0,
                description="Dossier requests 6500 EUR annual subsidy",
                evidence=ev,
            ),
            LinearConstraint(
                constraint_id="c_decree_cap",
                terms=(LinearTerm(var="aid_eur", coeff=1.0),),
                operator="<=",
                rhs=5000.0,
                description="Decree 2024-1290 caps annual subsidy at 5000 EUR",
                evidence=ev,
            ),
            LinearConstraint(
                constraint_id="c_irrelevant_headcount",
                terms=(LinearTerm(var="headcount", coeff=1.0),),
                operator="<=",
                rhs=250.0,
                description="Unrelated headcount ceiling",
            ),
            LinearConstraint(
                constraint_id="c_irrelevant_positive",
                terms=(LinearTerm(var="aid_eur", coeff=1.0),),
                operator=">=",
                rhs=0.0,
                description="Non-negative subsidy",
            ),
        ],
        label="subsidy_cap_check",
    )
    assert unsat_res.status == "unsat"
    assert unsat_res.finding.passed is False
    assert set(unsat_res.minimal_unsat_core) == {"c_aid_claimed", "c_decree_cap"}
    assert unsat_res.finding.counterexample is not None
    assert set(unsat_res.finding.counterexample.conflicting_ids) == {
        "c_aid_claimed",
        "c_decree_cap",
    }
    assert unsat_res.finding.repair_hint is not None

    # 3. UNSAT boolean contradiction (mutually_exclusive + both asserted true)
    bool_unsat = solver.verify(
        bool_constraints=[
            BoolConstraint(
                constraint_id="b_cdi",
                kind="assert_true",
                variables=("is_cdi",),
            ),
            BoolConstraint(
                constraint_id="b_cdd",
                kind="assert_true",
                variables=("is_cdd",),
            ),
            BoolConstraint(
                constraint_id="b_mutex",
                kind="mutually_exclusive",
                variables=("is_cdi", "is_cdd"),
            ),
            BoolConstraint(
                constraint_id="b_irrelevant",
                kind="at_least_one",
                variables=("region_fr", "region_eu"),
            ),
        ],
        label="contract_mutex",
    )
    assert bool_unsat.status == "unsat"
    assert set(bool_unsat.minimal_unsat_core) == {"b_cdi", "b_cdd", "b_mutex"}


def test_engine_france_travail_subsidy_compliance_and_cross_source_contradiction() -> None:
    """End-to-end engine flags policy violation, Z3 UNSAT core, and SQL vs PDF contradictions."""
    sql_ev = (_sql_ev("sql:dsn_contracts"),)
    pdf_dossier_ev = (_doc_ev("doc:employer_dossier.pdf", (0, 50)),)
    pdf_decree_ev = (_doc_ev("doc:decree_2024_1290.pdf", (10, 80)),)

    store = FactStore(
        policy_rules=[
            PolicyRule(
                rule_id="decree_2024_1290_cap",
                name="Emploi Franc Annual Aid Ceiling",
                metric="annual_aid_eur",
                operator=PolicyOperator.LE,
                threshold=5000.0,
                evidence=pdf_decree_ev,
            ),
        ],
        numeric_facts=[
            NumericFact(
                fact_id="pdf_requested_aid",
                metric="annual_aid_eur",
                value=6500.0,
                entity="dossier:812345678",
                period="2026",
                unit="EUR",
                evidence=pdf_dossier_ev,
            ),
            # Cross-source numeric conflict: SQL says 48000000 EUR vs PDF says 62000000 EUR
            NumericFact(
                fact_id="sql_turnover",
                metric="annual_revenue_eur",
                value=48_000_000.0,
                entity="dossier:812345678",
                period="2025",
                unit="EUR",
                evidence=sql_ev,
            ),
            NumericFact(
                fact_id="pdf_turnover",
                metric="annual_revenue_eur",
                value=62_000_000.0,
                entity="dossier:812345678",
                period="2025",
                unit="EUR",
                evidence=pdf_dossier_ev,
            ),
        ],
        relational_facts=[
            # Cross-source categorical conflict: PDF says CDI, SQL DSN says CDD
            RelationalFact(
                fact_id="pdf_contract",
                predicate="CONTRACT_TYPE",
                subject="dossier:812345678",
                target="CDI",
                evidence=pdf_dossier_ev,
            ),
            RelationalFact(
                fact_id="sql_contract",
                predicate="CONTRACT_TYPE",
                subject="dossier:812345678",
                target="CDD",
                evidence=sql_ev,
            ),
        ],
    )

    grounded_claim = Claim(
        statement="Employer requested 6500 EUR annual subsidy under Decree 2024-1290.",
        status=EpistemicStatus.VERIFIED,
        confidence=0.95,
        evidence=pdf_dossier_ev,
    )
    ungrounded_claim = Claim(
        statement="Employer is definitely eligible for full 3-year bonus.",
        status=EpistemicStatus.INSUFFICIENT_EVIDENCE,
        confidence=0.2,
        evidence=(),
    )

    engine = SymbolicVerificationEngine()
    report = engine.verify(
        store,
        claims=[grounded_claim, ungrounded_claim],
        run_smt_fact_store_check=True,
    )

    assert report.overall_status == EpistemicStatus.CONTRADICTED
    assert len(report.contradictions) == 2  # numeric turnover + categorical contract_type
    assert any(v.rule_name == "policy_decree_2024_1290_cap" for v in report.violations)
    assert any(v.rule_name == "smt_fact_store_consistency_unsat_core" for v in report.violations)
    assert any(v.rule_name == "epistemic_ungrounded_claim" for v in report.violations)
    assert len(report.counterexamples) >= 4
    assert len(report.repair_hints) >= 4


def test_engine_verified_refuted_and_insufficient_evidence_outcomes() -> None:
    """SymbolicVerificationEngine distinguishes VERIFIED, REFUTED, and INSUFFICIENT_EVIDENCE."""
    ev = (_sql_ev("sql:clean_pnl"),)
    engine = SymbolicVerificationEngine()

    # 1. Clean VERIFIED case
    clean_store = FactStore(
        numeric_facts=[
            NumericFact(
                fact_id="r1",
                metric="revenue",
                value=50.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=ev,
            ),
            NumericFact(
                fact_id="c1",
                metric="cogs",
                value=32.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=ev,
            ),
            NumericFact(
                fact_id="g1",
                metric="gross_profit",
                value=18.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=ev,
            ),
        ]
    )
    valid_claim = Claim(
        statement="EMEA Q3 gross profit was $18.0M.",
        status=EpistemicStatus.VERIFIED,
        confidence=1.0,
        evidence=ev,
    )
    valid_hyp = Hypothesis(
        title="EMEA Gross Profit Accounting Valid",
        description="Revenue minus COGS equals gross profit.",
        status=EpistemicStatus.VERIFIED,
        supporting_claims=(valid_claim,),
    )
    verified_report = engine.verify(
        clean_store,
        claims=[valid_claim],
        hypotheses=[valid_hyp],
        variance_checks=[
            SegmentVarianceCheck(
                label="Clean Delta",
                total_delta=2.0,
                segment_deltas={"EMEA": 1.2, "NA": 0.8},
                evidence=ev,
            )
        ],
        mix_shift_analyses=[
            (
                "Clean Mix",
                [
                    SegmentPeriodPerformance(
                        segment="EMEA",
                        p1_numerator=20.0,
                        p1_denominator=50.0,
                        p2_numerator=22.0,
                        p2_denominator=50.0,
                        evidence=ev,
                    )
                ],
            )
        ],
        datalog_rules=DEFAULT_CONFLICT_OF_INTEREST_RULES,
        smt_linear_constraints=[
            LinearConstraint(
                constraint_id="non_neg_gp",
                terms=(LinearTerm(var="gp", coeff=1.0),),
                operator=">=",
                rhs=0.0,
            )
        ],
        run_smt_fact_store_check=True,
    )
    assert verified_report.overall_status == EpistemicStatus.VERIFIED
    assert len(verified_report.violations) == 0
    assert len(verified_report.passed_checks) >= 8

    # 2. REFUTED case (accounting violation without cross-source contradiction)
    bad_store = FactStore(
        numeric_facts=[
            NumericFact(
                fact_id="r2",
                metric="revenue",
                value=50.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=ev,
            ),
            NumericFact(
                fact_id="c2",
                metric="cogs",
                value=32.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=ev,
            ),
            NumericFact(
                fact_id="g2",
                metric="gross_profit",
                value=25.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=ev,
            ),
        ]
    )
    refuted_report = engine.verify(bad_store)
    assert refuted_report.overall_status == EpistemicStatus.REFUTED
    assert len(refuted_report.violations) == 1

    # 3. INSUFFICIENT_EVIDENCE case (ungrounded hypothesis)
    empty_store = FactStore()
    ungrounded_hyp = Hypothesis(
        title="Unverified Speculation",
        description="No supporting evidence retrieved.",
        status=EpistemicStatus.INSUFFICIENT_EVIDENCE,
        supporting_claims=(),
    )
    insuff_report = engine.verify(empty_store, hypotheses=[ungrounded_hyp])
    assert insuff_report.overall_status == EpistemicStatus.INSUFFICIENT_EVIDENCE
    assert any(v.rule_name == "epistemic_ungrounded_hypothesis" for v in insuff_report.violations)


def test_epistemic_cross_modality_numeric_vs_policy_contradiction() -> None:
    """SQL numeric record breaching a Document policy cap emits a cross-source Contradiction."""
    sql_ev = (_sql_ev("sql:invoice_ledger"),)
    doc_ev = (_doc_ev("doc:signed_contract.pdf", (0, 60)),)
    store = FactStore(
        numeric_facts=[
            NumericFact(
                fact_id="sql_discount",
                metric="discount_pct",
                value=18.0,
                entity="ACME-2026",
                period="2026",
                unit="percent",
                evidence=sql_ev,
            )
        ],
        policy_rules=[
            PolicyRule(
                rule_id="contract_cap",
                name="Signed Contract Discount Cap",
                metric="discount_pct",
                operator=PolicyOperator.LE,
                threshold=12.5,
                entity_scope="ACME-2026",
                period_scope="2026",
                evidence=doc_ev,
            )
        ],
    )

    report = SymbolicVerificationEngine().verify(store, run_smt_fact_store_check=True)
    assert report.overall_status == EpistemicStatus.CONTRADICTED
    assert any(
        c.rule_name == "epistemic_cross_source_policy_contradiction" for c in report.contradictions
    )
    assert any(v.rule_name == "smt_fact_store_consistency_unsat_core" for v in report.violations)
