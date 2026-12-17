"""Lightweight local MLflow SQLite experiment tracker for LLM benchmarks."""

from collections.abc import Sequence
from typing import Any, Literal

from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field


class BenchmarkCaseResult(BaseModel):
    """Per-case accuracy, schema adherence, and inference telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=256)
    language: Literal["fr", "en"]
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    json_valid: bool
    timed_out: bool = False
    retry_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    parsed_output: dict[str, Any] | None = None
    error: str | None = None
    notes: str | None = None


class BenchmarkRunSummary(BaseModel):
    """Aggregated benchmark metrics for a single model + thinking configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    num_ctx: int = Field(ge=512)
    thinking_enabled: bool
    case_count: int = Field(ge=0)
    avg_latency_ms: float = Field(ge=0.0)
    avg_tokens_per_sec: float = Field(ge=0.0)
    json_adherence_rate: float = Field(ge=0.0, le=1.0)
    avg_retries: float = Field(ge=0.0)
    accuracy_score: float = Field(ge=0.0, le=1.0)
    timeout_count: int = Field(default=0, ge=0)
    swap_delta_mb: float
    cases: tuple[BenchmarkCaseResult, ...] = ()
    run_id: str | None = None


def aggregate_benchmark_summary(
    *,
    model: str,
    num_ctx: int,
    thinking_enabled: bool,
    cases: Sequence[BenchmarkCaseResult],
    swap_delta_mb: float,
) -> BenchmarkRunSummary:
    """Compute aggregate latency, throughput, JSON adherence, retries, and accuracy."""
    case_tuple = tuple(cases)
    count = len(case_tuple)
    if count == 0:
        return BenchmarkRunSummary(
            model=model,
            num_ctx=num_ctx,
            thinking_enabled=thinking_enabled,
            case_count=0,
            avg_latency_ms=0.0,
            avg_tokens_per_sec=0.0,
            json_adherence_rate=0.0,
            avg_retries=0.0,
            accuracy_score=0.0,
            timeout_count=0,
            swap_delta_mb=round(swap_delta_mb, 2),
            cases=(),
        )

    avg_latency_ms = round(sum(c.latency_ms for c in case_tuple) / count, 3)
    avg_tps = round(sum(c.tokens_per_sec for c in case_tuple) / count, 3)
    json_adherence_rate = round(sum(1 for c in case_tuple if c.json_valid) / count, 4)
    avg_retries = round(sum(c.retry_count for c in case_tuple) / count, 4)
    accuracy_score = round(sum(c.score for c in case_tuple) / count, 4)
    timeout_count = sum(1 for c in case_tuple if c.timed_out)

    return BenchmarkRunSummary(
        model=model,
        num_ctx=num_ctx,
        thinking_enabled=thinking_enabled,
        case_count=count,
        avg_latency_ms=avg_latency_ms,
        avg_tokens_per_sec=avg_tps,
        json_adherence_rate=json_adherence_rate,
        avg_retries=avg_retries,
        accuracy_score=accuracy_score,
        timeout_count=timeout_count,
        swap_delta_mb=round(swap_delta_mb, 2),
        cases=case_tuple,
    )


class BenchmarkTracker:
    """Thin local MLflow client logging benchmark params, metrics, and per-case JSON artifacts."""

    def __init__(
        self,
        *,
        tracking_uri: str = "sqlite:///./mlruns.db",
        experiment_name: str = "insightops-llm-benchmark",
    ) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._client = MlflowClient(tracking_uri=tracking_uri)

    @property
    def tracking_uri(self) -> str:
        """Return configured MLflow tracking URI."""
        return self._tracking_uri

    @property
    def experiment_name(self) -> str:
        """Return configured MLflow experiment name."""
        return self._experiment_name

    def _get_or_create_experiment_id(self) -> str:
        existing = self._client.get_experiment_by_name(self._experiment_name)
        if existing is not None:
            return str(existing.experiment_id)
        return str(self._client.create_experiment(self._experiment_name))

    def log_run(
        self,
        summary: BenchmarkRunSummary,
        *,
        run_name: str | None = None,
    ) -> str:
        """Log one model benchmark run to local SQLite MLflow and return the MLflow run_id."""
        experiment_id = self._get_or_create_experiment_id()
        mode_tag = "thinking" if summary.thinking_enabled else "no-thinking"
        resolved_name = run_name or f"{summary.model}__{mode_tag}"

        run = self._client.create_run(
            experiment_id=experiment_id,
            run_name=resolved_name,
            tags={
                "insightops.component": "llm_benchmark",
                "insightops.model": summary.model,
                "insightops.thinking_mode": mode_tag,
            },
        )
        run_id = str(run.info.run_id)
        try:
            self._client.log_param(run_id, "model", summary.model)
            self._client.log_param(run_id, "num_ctx", str(summary.num_ctx))
            self._client.log_param(
                run_id, "thinking_enabled", str(summary.thinking_enabled).lower()
            )
            self._client.log_param(run_id, "case_count", str(summary.case_count))

            self._client.log_metric(run_id, "avg_latency_ms", summary.avg_latency_ms)
            self._client.log_metric(run_id, "avg_tokens_per_sec", summary.avg_tokens_per_sec)
            self._client.log_metric(run_id, "json_adherence_rate", summary.json_adherence_rate)
            self._client.log_metric(run_id, "avg_retries", summary.avg_retries)
            self._client.log_metric(run_id, "accuracy_score", summary.accuracy_score)
            self._client.log_metric(run_id, "timeout_count", float(summary.timeout_count))
            self._client.log_metric(run_id, "swap_delta_mb", summary.swap_delta_mb)

            self._client.log_dict(
                run_id,
                summary.model_copy(update={"run_id": run_id}).model_dump(mode="json"),
                "summary.json",
            )
            for case in summary.cases:
                self._client.log_dict(
                    run_id,
                    case.model_dump(mode="json"),
                    f"cases/{case.case_id}.json",
                )
            self._client.set_terminated(run_id, status="FINISHED")
        except Exception:
            self._client.set_terminated(run_id, status="FAILED")
            raise
        return run_id
