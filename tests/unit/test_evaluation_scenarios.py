"""Unit tests for 12-scenario suite, DB isolation guards, and core symbolic upgrades."""

from collections import Counter

import pytest
from pydantic import SecretStr

from evaluation.scenarios import (
    AnomalyType,
    ScenarioCategory,
    build_benchmark_scenarios,
    get_scenario_by_id,
)
from evaluation.seeder import (
    BENCHMARK_DATABASE_NAME,
    BENCHMARK_QDRANT_PREFIX,
    assert_isolated_benchmark_db,
    build_benchmark_settings,
)
from insightops.domain.epistemic import EpistemicStatus
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.intelligence.symbolic import (
    DEFAULT_SUPPLY_CHAIN_RULES,
    FactStore,
    RelationalFact,
    TemporalAndDatalogVerifier,
    infer_temporal_events_from_rows,
)


def test_benchmark_scenarios_stratification_and_referential_integrity() -> None:
    """Exactly 12 deterministic scenarios (6 categories x 2 cases) with valid seeds & labels."""
    scenarios = build_benchmark_scenarios()
    assert len(scenarios) == 12

    # Determinism check
    assert scenarios == build_benchmark_scenarios()

    # Exact 6 categories x 2 cases each
    cat_counts = Counter(s.category for s in scenarios)
    assert len(cat_counts) == 6
    for cat in ScenarioCategory:
        assert cat_counts[cat] == 2, f"Expected 2 scenarios in {cat}, got {cat_counts[cat]}"

    # Balanced across public_sector and enterprise_bi
    domain_counts = Counter(s.domain for s in scenarios)
    assert domain_counts["public_sector"] == 6
    assert domain_counts["enterprise_bi"] == 6

    # Unique IDs and all dynamic SQL tables prefixed with bench_
    ids = [s.scenario_id for s in scenarios]
    assert len(set(ids)) == 12
    assert (
        get_scenario_by_id("sp_01_public_placements").category == ScenarioCategory.SIMPSONS_PARADOX
    )
    with pytest.raises(KeyError):
        get_scenario_by_id("nonexistent_id")

    for sc in scenarios:
        node_labels = {n.label for n in sc.kg_nodes}
        for edge in sc.kg_edges:
            assert edge.source_label in node_labels
            assert edge.target_label in node_labels
        for tbl in sc.sql_tables:
            assert tbl.table_name.startswith("bench_")
            col_names = {c[0] for c in tbl.columns}
            for row in tbl.rows:
                assert set(row.keys()) == col_names

        if sc.category == ScenarioCategory.CLEAN_COMPLIANT:
            assert sc.expected_verdict == EpistemicStatus.VERIFIED
            assert sc.expected_anomalies == ()
        elif sc.category == ScenarioCategory.INSUFFICIENT_EVIDENCE:
            assert sc.expected_verdict == EpistemicStatus.INSUFFICIENT_EVIDENCE
            assert sc.expected_anomalies == ()
        elif sc.category == ScenarioCategory.POLICY_CONTRADICTION:
            assert sc.expected_verdict == EpistemicStatus.CONTRADICTED
            assert AnomalyType.POLICY_VIOLATION in sc.expected_anomalies
            assert AnomalyType.CROSS_SOURCE_CONTRADICTION in sc.expected_anomalies
            assert AnomalyType.Z3_UNSAT_CORE in sc.expected_anomalies
        else:
            assert sc.expected_verdict == EpistemicStatus.REFUTED
            assert len(sc.expected_anomalies) >= 1


def test_benchmark_seeder_refuses_non_test_database_or_prefix() -> None:
    """assert_isolated_benchmark_db blocks accidental writes to dev insightops DB or Qdrant."""
    safe = build_benchmark_settings(ollama_model="qwen3.5:4b")
    assert_isolated_benchmark_db(safe)
    assert safe.qdrant_collection_prefix == BENCHMARK_QDRANT_PREFIX
    assert BENCHMARK_DATABASE_NAME in safe.database_url.get_secret_value()

    bad_db = safe.model_copy(
        update={
            "database_url": SecretStr(
                "postgresql+asyncpg://insightops:insightops_dev@127.0.0.1:5432/insightops"
            )
        }
    )
    with pytest.raises(RuntimeError, match="non-test database"):
        assert_isolated_benchmark_db(bad_db)

    bad_qdrant = safe.model_copy(update={"qdrant_collection_prefix": "insightops"})
    with pytest.raises(RuntimeError, match="non-benchmark Qdrant prefix"):
        assert_isolated_benchmark_db(bad_qdrant)


def test_infer_temporal_events_from_rows_and_supply_chain_risk_datalog() -> None:
    """Core symbolic helpers detect SQL timestamp inversions and 3-hop SUPPLY_CHAIN_RISK."""
    sql_ev = (
        EvidenceRef(
            source_type=EvidenceSourceType.SQL,
            source_id="sql:query:abc123",
            content_hash="a" * 64,
            row_digest="a" * 64,
        ),
    )
    events = infer_temporal_events_from_rows(
        [
            {
                "event_id": "evt_effect",
                "label": "Margin Drop",
                "entity": "EMEA",
                "occurred_at": "2026-08-05T09:00:00Z",
            },
            {
                "event_id": "evt_cause",
                "label": "Freight Surcharge",
                "entity": "EMEA",
                "occurred_at": "2026-09-18T12:00:00Z",
            },
        ],
        evidence=sql_ev,
    )
    assert len(events) == 2

    store = FactStore(
        temporal_events=events,
        relational_facts=[
            # Match by event label (case-insensitive) as well as event_id
            RelationalFact(
                fact_id="rel_cause",
                predicate="CAUSES",
                subject="Freight Surcharge",
                target="Margin Drop",
                evidence=sql_ev,
            ),
            # 3-hop disrupted supply chain
            RelationalFact(
                fact_id="d1",
                predicate="DISRUPTED_BY",
                subject="Tier3",
                target="Strike",
                evidence=sql_ev,
            ),
            RelationalFact(
                fact_id="s1", predicate="SUPPLIES", subject="Tier3", target="Tier2", evidence=sql_ev
            ),
            RelationalFact(
                fact_id="s2", predicate="SUPPLIES", subject="Tier2", target="Tier1", evidence=sql_ev
            ),
            RelationalFact(
                fact_id="s3", predicate="SUPPLIES", subject="Tier1", target="Plant", evidence=sql_ev
            ),
        ],
    )
    verifier = TemporalAndDatalogVerifier()
    temp_findings = verifier.verify_temporal_precedence(store)
    assert len(temp_findings) == 1
    assert temp_findings[0].passed is False
    assert temp_findings[0].rule_name == "temporal_causal_precedence"

    evaluation, datalog_findings = verifier.verify_datalog_rules(
        store,
        DEFAULT_SUPPLY_CHAIN_RULES,
        flag_predicates=("SUPPLY_CHAIN_RISK",),
    )
    assert evaluation.converged is True
    assert any(
        f.rule_name == "datalog_supply_chain_risk" and not f.passed for f in datalog_findings
    )
