"""Unit tests for FactStore, accounting identities, variance conservation, and Simpson's paradox."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from insightops.core.errors import ResourceValidationError
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType
from insightops.intelligence.symbolic import (
    AccountingVerifier,
    FactStore,
    NumericFact,
    SegmentPeriodPerformance,
    SegmentVarianceCheck,
    TemporalEvent,
    VerificationSeverity,
    infer_mix_shift_segments_from_rows,
)


def _sql_ev(source_id: str = "sql:ledger") -> EvidenceRef:
    return EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id=source_id,
        content_hash="a" * 64,
        row_digest="b" * 64,
    )


def test_fact_store_requires_evidence_and_rejects_duplicates() -> None:
    """FactStore enforces EvidenceRef grounding, tz-aware events, and unique IDs."""
    with pytest.raises(ValidationError):
        NumericFact(
            fact_id="no_ev",
            metric="revenue",
            value=100.0,
            entity="EMEA",
            period="2026-Q3",
            evidence=(),
        )

    now = datetime(2026, 8, 1, tzinfo=UTC)
    with pytest.raises(ValidationError):
        TemporalEvent(
            event_id="ev_naive",
            label="Naive event",
            entity="EMEA",
            occurred_at=datetime(2026, 8, 1),  # naive
            evidence=(_sql_ev(),),
        )
    with pytest.raises(ValidationError):
        TemporalEvent(
            event_id="ev_bad_interval",
            label="Inverted interval",
            entity="EMEA",
            occurred_at=now,
            ended_at=now - timedelta(hours=1),
            evidence=(_sql_ev(),),
        )

    store = FactStore()
    fact = NumericFact(
        fact_id="rev_emea",
        metric="revenue",
        value=50.0,
        entity="EMEA",
        period="2026-Q3",
        evidence=(_sql_ev(),),
    )
    store.add_numeric(fact)
    assert store.get_numeric("rev_emea") == fact
    assert len(store.all_evidence()) == 1

    with pytest.raises(ResourceValidationError, match="Duplicate NumericFact"):
        store.add_numeric(fact)


def test_accounting_identities_valid_and_invalid_counterexamples() -> None:
    """AccountingVerifier passes valid identities and flags arithmetic/ratio errors."""
    ev = _sql_ev("sql:regional_pnl")
    store = FactStore(
        numeric_facts=[
            # NA: valid Gross Profit, Gross Margin (%), Operating Profit, and Budget Balance
            NumericFact(
                fact_id="na_rev",
                metric="revenue",
                value=45.0,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_cogs",
                metric="cogs",
                value=22.5,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_gp",
                metric="gross_profit",
                value=22.5,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_gm",
                metric="gross_margin",
                value=50.0,
                entity="NA",
                period="2026-Q3",
                unit="percent",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_opex",
                metric="opex",
                value=10.0,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_op",
                metric="operating_profit",
                value=12.5,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_alloc",
                metric="allocated_budget",
                value=100.0,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_spent",
                metric="spent_budget",
                value=72.0,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="na_rem",
                metric="remaining_budget",
                value=28.0,
                entity="NA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            # EMEA: planted arithmetic error in Gross Profit (20.0 instead of 18.0) and ratio error
            NumericFact(
                fact_id="emea_rev",
                metric="revenue",
                value=50.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="emea_cogs",
                metric="cogs",
                value=32.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="emea_gp",
                metric="gross_profit",
                value=20.0,
                entity="EMEA",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="emea_gm",
                metric="gross_margin",
                value=0.36,
                entity="EMEA",
                period="2026-Q3",
                unit="ratio",
                evidence=(ev,),
            ),
            # Zero-revenue division guard
            NumericFact(
                fact_id="zero_rev",
                metric="revenue",
                value=0.0,
                entity="ZERO",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="zero_gp",
                metric="gross_profit",
                value=0.0,
                entity="ZERO",
                period="2026-Q3",
                evidence=(ev,),
            ),
            NumericFact(
                fact_id="zero_gm",
                metric="gross_margin",
                value=0.0,
                entity="ZERO",
                period="2026-Q3",
                unit="ratio",
                evidence=(ev,),
            ),
        ]
    )

    verifier = AccountingVerifier(epsilon=1e-4)
    findings = verifier.verify_identities(store)

    passed = [f for f in findings if f.passed]
    violations = [f for f in findings if not f.passed]

    assert len(passed) == 4  # All 4 NA identities pass
    assert len(violations) == 3  # EMEA GP, EMEA GM (20/50 != 0.36), ZERO GM division by zero

    gp_err = next(v for v in violations if v.rule_name == "accounting_gross_profit_identity")
    assert gp_err.counterexample is not None
    assert gp_err.counterexample.expected["gross_profit"] == pytest.approx(18.0)
    assert gp_err.counterexample.observed["gross_profit"] == pytest.approx(20.0)
    assert "emea_gp" in gp_err.counterexample.conflicting_ids
    assert gp_err.repair_hint is not None


def test_segment_variance_conservation_pass_and_mismatch() -> None:
    """Segment variance conservation verifies sum(segment_deltas) == total_delta within epsilon."""
    verifier = AccountingVerifier(epsilon=1e-3)
    ev = (_sql_ev("sql:variance"),)

    ok = verifier.verify_segment_variance_conservation(
        SegmentVarianceCheck(
            label="Q3 Gross Profit Delta",
            total_delta=-3.5,
            segment_deltas={"EMEA": -2.1, "APAC": -1.4, "NA": 0.0},
            unit="MUSD",
            evidence=ev,
        )
    )
    assert ok.passed is True

    bad = verifier.verify_segment_variance_conservation(
        SegmentVarianceCheck(
            label="Q3 Gross Profit Delta (Incomplete)",
            total_delta=-5.0,
            segment_deltas={"EMEA": -2.1, "APAC": -1.4},
            unit="MUSD",
            evidence=ev,
        )
    )
    assert bad.passed is False
    assert bad.severity == VerificationSeverity.VIOLATION
    assert bad.counterexample is not None
    assert bad.counterexample.observed["residual"] == pytest.approx(-1.5)


def test_simpsons_paradox_mix_shift_decomposition_both_directions_and_aligned() -> None:
    """Mix-shift decomposition detects classic Simpson's paradox reversals and conserves deltas."""
    verifier = AccountingVerifier(epsilon=1e-5)
    ev = (_sql_ev("sql:mix_shift"),)

    # Classic paradox: Enterprise improves 60%->62%, SMB improves 32%->37%,
    # yet aggregate margin drops 46.0% -> 43.25% due to SMB volume mix shift!
    paradox_neg = verifier.analyze_mix_shift(
        "Company Gross Margin Q2->Q3",
        [
            SegmentPeriodPerformance(
                segment="Enterprise",
                p1_numerator=30.0,
                p1_denominator=50.0,
                p2_numerator=18.6,
                p2_denominator=30.0,
                evidence=ev,
            ),
            SegmentPeriodPerformance(
                segment="SMB",
                p1_numerator=16.0,
                p1_denominator=50.0,
                p2_numerator=33.3,
                p2_denominator=90.0,
                evidence=ev,
            ),
        ],
    )
    assert paradox_neg.simpsons_paradox_detected is True
    assert paradox_neg.direction == "segments_improved_aggregate_declined"
    assert paradox_neg.p1_aggregate_rate == pytest.approx(0.46)
    assert paradox_neg.p2_aggregate_rate == pytest.approx(0.4325)
    assert paradox_neg.rate_effect > 0.0
    assert paradox_neg.mix_effect < 0.0
    assert (
        paradox_neg.rate_effect + paradox_neg.mix_effect + paradox_neg.interaction_effect
    ) == pytest.approx(paradox_neg.aggregate_delta, abs=1e-5)
    assert paradox_neg.finding.passed is False
    assert paradox_neg.finding.counterexample is not None

    # Reverse paradox: both segments decline, yet aggregate rises due to high-margin mix growth
    paradox_pos = verifier.analyze_mix_shift(
        "Reverse Paradox Margin",
        [
            SegmentPeriodPerformance(
                segment="Enterprise",
                p1_numerator=18.0,
                p1_denominator=30.0,  # 60%
                p2_numerator=52.2,
                p2_denominator=90.0,  # 58% (declined)
                evidence=ev,
            ),
            SegmentPeriodPerformance(
                segment="SMB",
                p1_numerator=28.0,
                p1_denominator=70.0,  # 40%
                p2_numerator=3.5,
                p2_denominator=10.0,  # 35% (declined)
                evidence=ev,
            ),
        ],
    )
    assert paradox_pos.simpsons_paradox_detected is True
    assert paradox_pos.direction == "segments_declined_aggregate_improved"

    # Aligned: both segments improve and aggregate improves
    aligned = verifier.analyze_mix_shift(
        "Aligned Margin Growth",
        [
            SegmentPeriodPerformance(
                segment="Enterprise",
                p1_numerator=25.0,
                p1_denominator=50.0,
                p2_numerator=30.0,
                p2_denominator=50.0,
                evidence=ev,
            ),
            SegmentPeriodPerformance(
                segment="SMB",
                p1_numerator=15.0,
                p1_denominator=50.0,
                p2_numerator=20.0,
                p2_denominator=50.0,
                evidence=ev,
            ),
        ],
    )
    assert aligned.simpsons_paradox_detected is False
    assert aligned.direction == "aligned"
    assert aligned.finding.passed is True


def test_infer_mix_shift_segments_from_generic_sql_rows() -> None:
    """infer_mix_shift_segments_from_rows detects arbitrary two-period rate tables."""
    ev = (_sql_ev("sql:commercial_margin"),)
    rows = [
        {"channel": "Enterprise", "quarter": "2026-Q2", "gross_profit": 30.0, "revenue": 50.0},
        {"channel": "Enterprise", "quarter": "2026-Q3", "gross_profit": 18.6, "revenue": 30.0},
        {"channel": "SMB", "quarter": "2026-Q2", "gross_profit": 16.0, "revenue": 50.0},
        {"channel": "SMB", "quarter": "2026-Q3", "gross_profit": 33.3, "revenue": 90.0},
    ]
    segments = infer_mix_shift_segments_from_rows(rows, evidence=ev)
    assert len(segments) == 2
    decomp = AccountingVerifier().analyze_mix_shift("Commercial Margin", segments)
    assert decomp.simpsons_paradox_detected is True
    assert decomp.direction == "segments_improved_aggregate_declined"
    # Non-two-period or too-small tables return []
    assert infer_mix_shift_segments_from_rows(rows[:2], evidence=ev) == []
