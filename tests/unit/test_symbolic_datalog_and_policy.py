"""Unit tests for temporal precedence, fixed-point Datalog, NetworkX projection, and policies."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.intelligence.symbolic import (
    DEFAULT_CONFLICT_OF_INTEREST_RULES,
    DEFAULT_SUPPLY_CHAIN_RULES,
    CausalLink,
    DatalogAtom,
    DatalogRule,
    FactStore,
    NumericFact,
    PolicyOperator,
    PolicyRule,
    RelationalFact,
    TemporalAndDatalogVerifier,
    TemporalEvent,
)


def _doc_ev(source_id: str = "doc:audit.pdf", span: tuple[int, int] = (0, 20)) -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id=source_id,
        content_hash="c" * 64,
        page_number=1,
        char_start=span[0],
        char_end=span[1],
    )


def test_temporal_precedence_valid_inverted_and_missing_events() -> None:
    """Temporal precedence enforces t_cause <= t_effect and emits CounterexampleWitness."""
    t_aug = datetime(2026, 8, 1, 9, 0, tzinfo=UTC)
    t_sep = t_aug + timedelta(days=31)
    t_oct = t_sep + timedelta(days=30)
    ev = (_doc_ev("doc:timeline.pdf"),)

    store = FactStore(
        temporal_events=[
            TemporalEvent(
                event_id="evt_surcharge",
                label="Freight surcharge hike",
                entity="EMEA",
                occurred_at=t_aug,
                evidence=ev,
            ),
            TemporalEvent(
                event_id="evt_margin_drop",
                label="EMEA margin compression",
                entity="EMEA",
                occurred_at=t_sep,
                evidence=ev,
            ),
            TemporalEvent(
                event_id="evt_contract_reneg",
                label="Carrier contract renegotiation",
                entity="EMEA",
                occurred_at=t_oct,
                evidence=ev,
            ),
        ],
        relational_facts=[
            # Valid FactStore causal relation: Aug -> Sep
            RelationalFact(
                fact_id="rel_valid",
                predicate="CAUSES",
                subject="evt_surcharge",
                target="evt_margin_drop",
                evidence=ev,
            ),
            # Invalid temporal inversion: Oct -> Sep
            RelationalFact(
                fact_id="rel_inverted",
                predicate="CAUSES",
                subject="evt_contract_reneg",
                target="evt_margin_drop",
                evidence=ev,
            ),
        ],
    )

    verifier = TemporalAndDatalogVerifier()
    findings = verifier.verify_temporal_precedence(
        store,
        causal_links=[
            CausalLink(cause_event_id="evt_missing", effect_event_id="evt_margin_drop", evidence=ev)
        ],
    )

    passed = [f for f in findings if f.passed]
    violations = [f for f in findings if not f.passed]
    assert len(passed) == 1
    assert len(violations) == 2

    inversion = next(v for v in violations if v.rule_name == "temporal_causal_precedence")
    assert inversion.counterexample is not None
    assert inversion.counterexample.conflicting_ids == ("evt_contract_reneg", "evt_margin_drop")
    assert inversion.counterexample.observed["inversion_seconds"] > 0

    missing = next(v for v in violations if v.rule_name == "temporal_event_missing")
    assert missing.details["missing_event_id"] == "evt_missing"


def test_datalog_conflict_of_interest_chain_and_networkx_impact_paths() -> None:
    """Bottom-up Datalog derives multi-hop conflicts and NetworkX projects exact causal paths."""
    # Unsafe non-range-restricted rule must fail validation
    with pytest.raises(ValidationError, match="range-restricted"):
        DatalogRule(
            name="unsafe_rule",
            head=DatalogAtom(predicate="BAD", terms=("?x", "?unbound")),
            body=(DatalogAtom(predicate="OWNS", terms=("?x", "?y")),),
        )

    ev = (_doc_ev("doc:registry.pdf"),)
    store = FactStore(
        relational_facts=[
            RelationalFact(
                fact_id="f1",
                predicate="DIRECTOR_OF",
                subject="alice_dupont",
                target="holding_alpha",
                evidence=ev,
            ),
            RelationalFact(
                fact_id="f2",
                predicate="SUBSIDIARY_OF",
                subject="vendor_hexagone",
                target="holding_alpha",
                evidence=ev,
            ),
            RelationalFact(
                fact_id="f3",
                predicate="AWARDS_CONTRACT_TO",
                subject="alice_dupont",
                target="vendor_hexagone",
                evidence=ev,
            ),
            # Supply chain propagation chain
            RelationalFact(
                fact_id="s1",
                predicate="SUPPLIES",
                subject="port_rotterdam",
                target="vendor_hexagone",
                evidence=ev,
            ),
            RelationalFact(
                fact_id="s2",
                predicate="SUPPLIES",
                subject="vendor_hexagone",
                target="emea_warehouses",
                evidence=ev,
            ),
        ]
    )

    verifier = TemporalAndDatalogVerifier()
    rules = (*DEFAULT_CONFLICT_OF_INTEREST_RULES, *DEFAULT_SUPPLY_CHAIN_RULES)
    evaluation, findings = verifier.verify_datalog_rules(
        store,
        rules,
        flag_predicates=("CONFLICT_OF_INTEREST",),
    )

    assert evaluation.converged is True
    assert any(
        df.predicate == "CONFLICT_OF_INTEREST" and df.terms == ("alice_dupont", "vendor_hexagone")
        for df in evaluation.derived_facts
    )
    assert any(
        df.predicate == "IMPACTS" and df.terms == ("port_rotterdam", "emea_warehouses")
        for df in evaluation.derived_facts
    )

    assert len(findings) == 1
    assert findings[0].passed is False
    assert findings[0].counterexample is not None
    assert set(findings[0].counterexample.conflicting_ids) == {"f1", "f2", "f3"}

    # NetworkX subgraph projection finds exact multi-hop supply path
    graph = verifier.project_to_networkx(
        store,
        derived_facts=evaluation.derived_facts,
        predicates=("SUPPLIES",),
    )
    paths = verifier.find_impact_paths(graph, "port_rotterdam", "emea_warehouses")
    assert paths == [["port_rotterdam", "vendor_hexagone", "emea_warehouses"]]
    assert verifier.find_impact_paths(graph, "unknown_node", "emea_warehouses") == []


def test_policy_compliance_evaluator_commercial_and_public_sector_ceilings() -> None:
    """Policy evaluator enforces discount caps and public-sector subsidy/headcount rules."""
    ev_contract = (_doc_ev("doc:contract_cc2026.pdf", (0, 40)),)
    ev_decree = (_doc_ev("doc:decree_2024_1290.pdf", (10, 60)),)
    ev_dossier = (_doc_ev("doc:dossier.pdf", (0, 30)),)

    store = FactStore(
        policy_rules=[
            PolicyRule(
                rule_id="discount_cap",
                name="Commercial Discount Cap",
                metric="discount_percent",
                operator=PolicyOperator.LE,
                threshold=12.5,
                entity_scope="hexagone_sas",
                evidence=ev_contract,
            ),
            PolicyRule(
                rule_id="sme_headcount_limit",
                name="SME Headcount Strictly Below 250 FTE",
                metric="headcount_fte",
                operator=PolicyOperator.LT,
                threshold=250.0,
                evidence=ev_decree,
            ),
            PolicyRule(
                rule_id="min_contract_months",
                name="Minimum CDD Duration 6 Months",
                metric="contract_duration_months",
                operator=PolicyOperator.GE,
                threshold=6.0,
                evidence=ev_decree,
            ),
        ],
        numeric_facts=[
            # Violation: 15.0% > 12.5%
            NumericFact(
                fact_id="proposed_discount",
                metric="discount_percent",
                value=15.0,
                entity="hexagone_sas",
                period="2026-Q4",
                unit="percent",
                evidence=ev_dossier,
            ),
            # Compliant: 180 < 250 FTE
            NumericFact(
                fact_id="sme_fte",
                metric="headcount_fte",
                value=180.0,
                entity="lumiere_sarl",
                period="2026",
                unit="count",
                evidence=ev_dossier,
            ),
            # Compliant: 12 >= 6 months
            NumericFact(
                fact_id="cdd_months",
                metric="contract_duration_months",
                value=12.0,
                entity="lumiere_sarl",
                period="2026",
                unit="months",
                evidence=ev_dossier,
            ),
        ],
    )

    verifier = TemporalAndDatalogVerifier()
    findings = verifier.verify_policies(store)

    passed = [f for f in findings if f.passed]
    violations = [f for f in findings if not f.passed]
    assert len(passed) == 2
    assert len(violations) == 1
    assert violations[0].rule_name == "policy_discount_cap"
    assert violations[0].counterexample is not None
    assert violations[0].counterexample.conflicting_ids == ("discount_cap", "proposed_discount")
    assert violations[0].counterexample.observed["delta_from_threshold"] == pytest.approx(2.5)


def test_datalog_rule_derivation_not_shadowed_by_edb_fact() -> None:
    """An EDB fact sharing a head predicate must never suppress formal Datalog rule derivation."""
    ev = (_doc_ev("doc:registry.pdf"),)
    store = FactStore(
        relational_facts=[
            RelationalFact(
                fact_id="f1",
                predicate="DIRECTOR_OF",
                subject="alice_dupont",
                target="holding_alpha",
                evidence=ev,
            ),
            RelationalFact(
                fact_id="f2",
                predicate="SUBSIDIARY_OF",
                subject="vendor_hexagone",
                target="holding_alpha",
                evidence=ev,
            ),
            RelationalFact(
                fact_id="f3",
                predicate="AWARDS_CONTRACT_TO",
                subject="alice_dupont",
                target="vendor_hexagone",
                evidence=ev,
            ),
            # Redundant EDB assertion (e.g. echoed by an LLM from KG summary)
            RelationalFact(
                fact_id="llm_echo",
                predicate="CONFLICT_OF_INTEREST",
                subject="alice_dupont",
                target="vendor_hexagone",
                evidence=ev,
            ),
        ]
    )

    verifier = TemporalAndDatalogVerifier()
    evaluation, findings = verifier.verify_datalog_rules(
        store,
        DEFAULT_CONFLICT_OF_INTEREST_RULES,
        flag_predicates=("CONFLICT_OF_INTEREST",),
    )

    assert evaluation.converged is True
    assert len(findings) == 1
    assert findings[0].passed is False
    assert findings[0].rule_name == "datalog_conflict_of_interest"
    assert findings[0].counterexample is not None
    assert set(findings[0].counterexample.conflicting_ids) == {"f1", "f2", "f3"}
