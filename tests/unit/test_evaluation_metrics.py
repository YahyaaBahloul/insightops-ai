"""Unit tests for Wilson CIs, deterministic source-value grounding, metrics, and report output."""

from pathlib import Path

import pytest

from evaluation.metrics import (
    ArmRunResult,
    audit_claim_source_grounding,
    compute_arm_summary,
    extract_numeric_measurements,
    wilson_ci,
)
from evaluation.report import (
    append_checkpoint_result,
    load_checkpoint_results,
    render_ablation_markdown,
)
from evaluation.scenarios import AnomalyType, build_benchmark_scenarios
from insightops.domain.epistemic import EpistemicStatus
from insightops.domain.evidence import EvidenceRef, EvidenceSourceType


def test_wilson_ci_exact_bounds_and_validation() -> None:
    """Wilson score 95% CIs match exact mathematical formulas and reject invalid inputs."""
    half = wilson_ci(6, 12)
    assert half.rate == pytest.approx(0.5)
    assert 0.25 < half.ci_low < 0.26
    assert 0.74 < half.ci_high < 0.75
    assert "50.0% (6/12)" in half.format_summary()

    perfect = wilson_ci(12, 12)
    assert perfect.rate == 1.0
    assert perfect.ci_high == 1.0
    assert 0.75 < perfect.ci_low < 0.76

    zero = wilson_ci(0, 12)
    assert zero.rate == 0.0
    assert zero.ci_low == 0.0
    assert 0.24 < zero.ci_high < 0.25

    empty = wilson_ci(0, 0)
    assert empty.format_summary() == "N/A (0/0)"

    with pytest.raises(ValueError, match="Invalid binomial"):
        wilson_ci(5, 4)


def test_source_value_grounding_catches_misattribution_and_accepts_derived_rates() -> None:
    """Deterministic source-value audit catches misattributed numbers while allowing exact math."""
    sql_ref = EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id="sql:query:111",
        content_hash="1" * 64,
        row_digest="1" * 64,
    )
    pdf_ref = EvidenceRef(
        source_type=EvidenceSourceType.DOCUMENT,
        source_id="doc:decree.pdf",
        content_hash="2" * 64,
        page_number=1,
        char_start=0,
        char_end=80,
    )
    corpus = {
        "sql:query:111": (
            '[{"dossier_id": "FT-2026-8841", "disbursed_eur": 12000.0}, '
            '{"region": "Ile-de-France", "placed_count": 600, "cohort_size": 1000}]'
        ),
        "doc:decree.pdf": "Article 3: annual ceiling is 8000 EUR maximum for dossier FT-2026-8841.",
    }

    # Years, dossier IDs, and section numbers are stripped from measurement checks
    assert extract_numeric_measurements(
        "Under Article 3 in 2026, dossier FT-2026-8841 disbursed 12,000 EUR (60%)."
    ) == (12000.0, 60.0)

    # 1. Valid claim citing BOTH SQL and PDF (12,000, 8,000, and derived delta 4,000)
    ok_both = audit_claim_source_grounding(
        "Dossier FT-2026-8841 disbursed 12,000 EUR, exceeding the 8,000 EUR cap by 4,000 EUR.",
        cited_evidence_refs=(sql_ref, pdf_ref),
        source_corpus=corpus,
    )
    assert ok_both.source_value_grounded is True
    assert ok_both.ungrounded_numbers == ()

    # 2. Valid derived ratio (60% from 600/1000 in cited SQL)
    ok_ratio = audit_claim_source_grounding(
        "Ile-de-France achieved a 60% placement rate (600 of 1000).",
        cited_evidence_refs=(sql_ref,),
        source_corpus=corpus,
    )
    assert ok_ratio.source_value_grounded is True

    # 3. Source misattribution: cites SQL ONLY while claiming PDF's 8,000 EUR ceiling!
    misattributed = audit_claim_source_grounding(
        "The statutory ceiling is 8,000 EUR.",
        cited_evidence_refs=(sql_ref,),
        source_corpus=corpus,
    )
    assert misattributed.source_value_grounded is False
    assert 8000.0 in misattributed.ungrounded_numbers

    # 4. Fabricated number not present anywhere
    fabricated = audit_claim_source_grounding(
        "Disbursed 27,500 EUR according to ledger.",
        cited_evidence_refs=(sql_ref,),
        source_corpus=corpus,
    )
    assert fabricated.source_value_grounded is False
    assert 27500.0 in fabricated.ungrounded_numbers


def test_arm_summary_checkpoint_resume_and_markdown_rendering(tmp_path: Path) -> None:
    """Summary aggregation, JSONL checkpoint dedup, and Markdown report generation work cleanly."""
    scenarios = build_benchmark_scenarios()[:4]  # 2 SP + 2 PC
    sql_ref = EvidenceRef(
        source_type=EvidenceSourceType.SQL,
        source_id="sql:query:abc",
        content_hash="a" * 64,
        row_digest="a" * 64,
    )
    ok_claim = audit_claim_source_grounding(
        "SQL reported 12000 EUR.",
        cited_evidence_refs=(sql_ref,),
        source_corpus={"sql:query:abc": '{"disbursed_eur": 12000.0}'},
    )
    bad_claim = audit_claim_source_grounding(
        "SQL reported 99999 EUR.",
        cited_evidence_refs=(sql_ref,),
        source_corpus={"sql:query:abc": '{"disbursed_eur": 12000.0}'},
    )

    ckpt = tmp_path / "ablation.jsonl"
    # Initial erroneous run overwritten by retry in checkpoint
    stale = ArmRunResult(
        scenario_id=scenarios[0].scenario_id,
        category=scenarios[0].category,
        domain=scenarios[0].domain,
        arm="neuro_symbolic_full",
        model_name="qwen3.5:4b",
        expected_verdict=scenarios[0].expected_verdict,
        predicted_verdict=EpistemicStatus.INSUFFICIENT_EVIDENCE,
        latency_ms=1000.0,
        error="timeout",
    )
    append_checkpoint_result(ckpt, stale)

    clean_runs = [
        ArmRunResult(
            scenario_id=scenarios[0].scenario_id,
            category=scenarios[0].category,
            domain=scenarios[0].domain,
            arm="neuro_symbolic_full",
            model_name="qwen3.5:4b",
            expected_verdict=scenarios[0].expected_verdict,
            predicted_verdict=scenarios[0].expected_verdict,
            expected_anomalies=scenarios[0].expected_anomalies,
            detected_anomalies=scenarios[0].expected_anomalies,
            claims=(ok_claim,),
            evidence_refs=(sql_ref,),
            latency_ms=2000.0,
            tokens_per_sec=14.5,
            peak_rss_mb=320.0,
            swap_delta_mb=50.0,
        ),
        ArmRunResult(
            scenario_id=scenarios[2].scenario_id,
            category=scenarios[2].category,
            domain=scenarios[2].domain,
            arm="neuro_symbolic_full",
            model_name="qwen3.5:4b",
            expected_verdict=scenarios[2].expected_verdict,
            predicted_verdict=scenarios[2].expected_verdict,
            expected_anomalies=scenarios[2].expected_anomalies,
            detected_anomalies=scenarios[2].expected_anomalies,
            claims=(ok_claim,),
            evidence_refs=(sql_ref,),
            latency_ms=3000.0,
            tokens_per_sec=15.5,
            peak_rss_mb=340.0,
            swap_delta_mb=80.0,
        ),
        ArmRunResult(
            scenario_id=scenarios[0].scenario_id,
            category=scenarios[0].category,
            domain=scenarios[0].domain,
            arm="llm_only",
            model_name="qwen3.5:4b",
            expected_verdict=scenarios[0].expected_verdict,
            predicted_verdict=EpistemicStatus.VERIFIED,
            expected_anomalies=scenarios[0].expected_anomalies,
            detected_anomalies=(),
            claims=(bad_claim,),
            latency_ms=500.0,
            tokens_per_sec=16.0,
            peak_rss_mb=290.0,
            swap_delta_mb=10.0,
        ),
    ]
    for r in clean_runs:
        append_checkpoint_result(ckpt, r)

    loaded = load_checkpoint_results(ckpt)
    assert len(loaded) == 3  # Stale duplicate overwritten by latest entry

    ns_runs = [r for r in loaded if r.arm == "neuro_symbolic_full"]
    ns_summary = compute_arm_summary(ns_runs)
    assert ns_summary.verdict_accuracy.k == 2
    assert ns_summary.verdict_accuracy.n == 2
    assert ns_summary.macro_f1 == 1.0
    assert ns_summary.anomaly_recall.k == 4  # 1 + 3
    assert ns_summary.silent_hallucination_rate.k == 0
    assert ns_summary.citation_grounding_rate.k == 2

    llm_summary = compute_arm_summary([r for r in loaded if r.arm == "llm_only"])
    assert llm_summary.silent_hallucination_rate.k == 1
    assert llm_summary.false_verified_rate.k == 1
    assert llm_summary.numeric_misattribution_rate.k == 1

    md = render_ablation_markdown(
        scenarios=[scenarios[0], scenarios[2]],
        results=loaded,
        model_name="qwen3.5:4b",
        cooldown_seconds=5.0,
        max_iterations=3,
        mlflow_run_ids={"neuro_symbolic_full": "run-123"},
    )
    assert "## 1. Headline Ablation Results" in md
    assert "## 6. Threats to Validity" in md
    assert "sp_01_public_placements" in md
    assert AnomalyType.SIMPSONS_PARADOX.value in md
