"""Unit tests for BenchmarkTracker and SQLite MLflow logging."""

import json
from pathlib import Path

from mlflow.tracking import MlflowClient

from insightops.intelligence.llm import (
    BenchmarkCaseResult,
    BenchmarkTracker,
    aggregate_benchmark_summary,
)


def test_aggregate_benchmark_summary_empty_and_populated() -> None:
    """aggregate_benchmark_summary computes exact metrics for empty and populated runs."""
    empty = aggregate_benchmark_summary(
        model="qwen3.5:4b",
        num_ctx=8192,
        thinking_enabled=False,
        cases=[],
        swap_delta_mb=0.0,
    )
    assert empty.case_count == 0
    assert empty.accuracy_score == 0.0
    assert empty.json_adherence_rate == 0.0

    cases = [
        BenchmarkCaseResult(
            case_id="case_1",
            title="Subsidy FR",
            language="fr",
            passed=True,
            score=1.0,
            json_valid=True,
            retry_count=0,
            latency_ms=400.0,
            tokens_per_sec=40.0,
            prompt_tokens=100,
            completion_tokens=20,
            parsed_output={"eligible": True},
        ),
        BenchmarkCaseResult(
            case_id="case_2",
            title="Discount Cap",
            language="fr",
            passed=False,
            score=0.5,
            json_valid=False,
            timed_out=True,
            retry_count=2,
            latency_ms=800.0,
            tokens_per_sec=20.0,
            prompt_tokens=120,
            completion_tokens=30,
            error="ReadTimeout",
        ),
    ]
    summary = aggregate_benchmark_summary(
        model="nanbeige/Nanbeige4.3-3B:q4_k_m",
        num_ctx=8192,
        thinking_enabled=True,
        cases=cases,
        swap_delta_mb=12.345,
    )
    assert summary.case_count == 2
    assert summary.avg_latency_ms == 600.0
    assert summary.avg_tokens_per_sec == 30.0
    assert summary.json_adherence_rate == 0.5
    assert summary.avg_retries == 1.0
    assert summary.accuracy_score == 0.75
    assert summary.timeout_count == 1
    assert summary.swap_delta_mb == 12.35


def test_benchmark_tracker_logs_params_metrics_and_json_artifacts_to_sqlite(tmp_path: Path) -> None:
    """BenchmarkTracker persists params, metrics, and per-case JSON artifacts to SQLite MLflow."""
    db_path = tmp_path / "test_mlruns.db"
    tracking_uri = f"sqlite:///{db_path}"

    tracker = BenchmarkTracker(
        tracking_uri=tracking_uri,
        experiment_name="unit-llm-benchmark",
    )
    assert tracker.tracking_uri == tracking_uri
    assert tracker.experiment_name == "unit-llm-benchmark"

    case_a = BenchmarkCaseResult(
        case_id="fr_subsidy_decree",
        title="France Travail Subsidy",
        language="fr",
        passed=True,
        score=1.0,
        json_valid=True,
        retry_count=0,
        latency_ms=520.5,
        tokens_per_sec=44.2,
        prompt_tokens=180,
        completion_tokens=45,
        parsed_output={"eligible": True, "annual_aid_eur": 5000.0},
        notes="all checks passed",
    )
    case_b = BenchmarkCaseResult(
        case_id="en_regional_table",
        title="Regional Table",
        language="en",
        passed=True,
        score=0.75,
        json_valid=True,
        retry_count=1,
        latency_ms=680.5,
        tokens_per_sec=35.8,
        prompt_tokens=210,
        completion_tokens=50,
        parsed_output={"top_margin_region": "NA"},
        notes="partial match",
    )
    summary = aggregate_benchmark_summary(
        model="qwen3.5:4b",
        num_ctx=8192,
        thinking_enabled=False,
        cases=[case_a, case_b],
        swap_delta_mb=4.5,
    )

    run_id_1 = tracker.log_run(summary)
    # Second run reuses the existing experiment cleanly
    run_id_2 = tracker.log_run(
        summary.model_copy(update={"thinking_enabled": True}),
        run_name="custom-thinking-run",
    )
    assert run_id_1 != run_id_2

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id_1)
    assert run.info.status == "FINISHED"
    assert run.data.params["model"] == "qwen3.5:4b"
    assert run.data.params["num_ctx"] == "8192"
    assert run.data.params["thinking_enabled"] == "false"
    assert run.data.metrics["avg_latency_ms"] == 600.5
    assert run.data.metrics["avg_tokens_per_sec"] == 40.0
    assert run.data.metrics["json_adherence_rate"] == 1.0
    assert run.data.metrics["avg_retries"] == 0.5
    assert run.data.metrics["accuracy_score"] == 0.875
    assert run.data.metrics["timeout_count"] == 0.0
    assert run.data.metrics["swap_delta_mb"] == 4.5

    download_dir = tmp_path / "artifacts"
    download_dir.mkdir()
    summary_file = Path(client.download_artifacts(run_id_1, "summary.json", str(download_dir)))
    case_file = Path(
        client.download_artifacts(
            run_id_1,
            "cases/fr_subsidy_decree.json",
            str(download_dir),
        )
    )
    loaded_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    loaded_case = json.loads(case_file.read_text(encoding="utf-8"))
    assert loaded_summary["run_id"] == run_id_1
    assert loaded_case["case_id"] == "fr_subsidy_decree"
    assert loaded_case["parsed_output"]["annual_aid_eur"] == 5000.0
