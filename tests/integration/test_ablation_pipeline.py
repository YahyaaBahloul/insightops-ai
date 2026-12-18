"""Integration test verifying isolated 12x3 mock ablation pipeline, checkpointing, and MLflow."""

from pathlib import Path

import pytest

from evaluation.metrics import compute_arm_summary
from evaluation.report import load_checkpoint_results, log_ablation_to_mlflow
from evaluation.scenarios import build_benchmark_scenarios
from scripts.run_ablation_benchmark import run_benchmark

pytestmark = pytest.mark.integration


async def test_mock_ablation_pipeline_end_to_end_and_resume(tmp_path: Path) -> None:
    """Full 12-scenario x 3-arm mock benchmark seeds insightops_test, resumes, and logs MLflow."""
    scenarios = build_benchmark_scenarios()
    ckpt_path = tmp_path / "ablation_mock.jsonl"
    report_path = tmp_path / "m6_mock_report.md"

    results = await run_benchmark(
        arms=("llm_only", "rag_sql_no_judge", "neuro_symbolic_full"),
        model="mock-ablation-model",
        scenarios=scenarios,
        cooldown_seconds=0.0,
        checkpoint_path=ckpt_path,
        report_path=report_path,
        resume=False,
        mock=True,
        max_iterations=3,
        skip_mlflow=True,
    )

    assert len(results) == 36
    assert ckpt_path.exists()
    assert report_path.exists()

    llm_summary = compute_arm_summary([r for r in results if r.arm == "llm_only"])
    rag_summary = compute_arm_summary([r for r in results if r.arm == "rag_sql_no_judge"])
    ns_runs = [r for r in results if r.arm == "neuro_symbolic_full"]
    ns_summary = compute_arm_summary(ns_runs)

    assert llm_summary.error_count == 0
    assert rag_summary.error_count == 0
    assert ns_summary.error_count == 0
    assert ns_summary.verdict_accuracy.k == 12
    assert ns_summary.verdict_accuracy.n == 12
    assert ns_summary.false_positive_rate.k == 0
    assert ns_summary.abstention_accuracy.k == 2
    assert ns_summary.silent_hallucination_rate.k == 0
    assert ns_summary.anomaly_recall.k == ns_summary.anomaly_recall.n

    # Verify resume skips already-completed runs cleanly without duplicating JSONL lines
    line_count_before = len(ckpt_path.read_text(encoding="utf-8").splitlines())
    resumed = await run_benchmark(
        arms=("llm_only", "rag_sql_no_judge", "neuro_symbolic_full"),
        model="mock-ablation-model",
        scenarios=scenarios,
        cooldown_seconds=0.0,
        checkpoint_path=ckpt_path,
        report_path=report_path,
        resume=True,
        mock=True,
        max_iterations=3,
        skip_mlflow=True,
    )
    assert len(resumed) == 36
    assert len(ckpt_path.read_text(encoding="utf-8").splitlines()) == line_count_before
    assert len(load_checkpoint_results(ckpt_path)) == 36

    # Verify MLflow SQLite logging works cleanly to an isolated temporary SQLite DB
    mlflow_db = tmp_path / "mlruns_m6_test.db"
    run_ids = log_ablation_to_mlflow(
        tracking_uri=f"sqlite:///{mlflow_db}",
        experiment_name="insightops-m6-ablation-test",
        summaries=[ns_summary],
        results_by_arm={"neuro_symbolic_full": ns_runs},
        cooldown_seconds=0.0,
        max_iterations=3,
    )
    assert "neuro_symbolic_full" in run_ids
    assert mlflow_db.exists()

    report_text = report_path.read_text(encoding="utf-8")
    assert "## 1. Headline Ablation Results" in report_text
    assert "## 6. Threats to Validity" in report_text
