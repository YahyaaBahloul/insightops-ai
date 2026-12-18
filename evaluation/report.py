"""JSONL checkpoint I/O, MLflow experiment tracking, and Markdown report generation."""

import json
import os
import platform
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from evaluation.metrics import (
    ArmName,
    ArmRunResult,
    ArmSummaryMetrics,
    compute_arm_summary,
)
from evaluation.scenarios import BenchmarkScenario, ScenarioCategory
from insightops.core.system import collect_raw_memory_snapshot

ARM_ORDER: tuple[ArmName, ...] = (
    "llm_only",
    "rag_sql_no_judge",
    "neuro_symbolic_full",
)

ARM_LABELS: dict[ArmName, str] = {
    "llm_only": "1. LLM Only (No Tools / No Judge)",
    "rag_sql_no_judge": "2. RAG + SQL + KG (No Symbolic Judge)",
    "neuro_symbolic_full": "3. Full Neuro-Symbolic (Tools + Judge + CEGAR)",
}


def append_checkpoint_result(path: Path, result: ArmRunResult) -> None:
    """Append one ArmRunResult atomically as a single JSON line with fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = result.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def load_checkpoint_results(path: Path) -> list[ArmRunResult]:
    """Load persisted JSONL checkpoint results, deduplicating by latest (scenario_id, arm)."""
    if not path.exists():
        return []
    by_key: dict[tuple[str, ArmName], ArmRunResult] = {}
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = ArmRunResult.model_validate_json(stripped)
            by_key[(record.scenario_id, record.arm)] = record
    return list(by_key.values())


def log_ablation_to_mlflow(
    *,
    tracking_uri: str,
    experiment_name: str,
    summaries: Sequence[ArmSummaryMetrics],
    results_by_arm: dict[ArmName, list[ArmRunResult]],
    cooldown_seconds: float,
    max_iterations: int,
) -> dict[ArmName, str]:
    """Log each ablation arm's metrics and per-scenario JSON artifacts to local SQLite MLflow."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    run_ids: dict[ArmName, str] = {}
    for summary in summaries:
        run_name = f"m6-{summary.arm}-{summary.model_name}"
        with mlflow.start_run(run_name=run_name) as active_run:
            mlflow.log_params(
                {
                    "arm": summary.arm,
                    "model_name": summary.model_name,
                    "scenario_count": summary.run_count,
                    "cooldown_seconds": cooldown_seconds,
                    "max_iterations": max_iterations,
                }
            )
            mlflow.log_metrics(
                {
                    "verdict_accuracy": summary.verdict_accuracy.rate,
                    "verdict_accuracy_ci_low": summary.verdict_accuracy.ci_low,
                    "verdict_accuracy_ci_high": summary.verdict_accuracy.ci_high,
                    "macro_f1": summary.macro_f1,
                    "anomaly_recall": summary.anomaly_recall.rate,
                    "false_positive_rate": summary.false_positive_rate.rate,
                    "silent_hallucination_rate": summary.silent_hallucination_rate.rate,
                    "false_verified_rate": summary.false_verified_rate.rate,
                    "numeric_misattribution_rate": summary.numeric_misattribution_rate.rate,
                    "citation_grounding_rate": summary.citation_grounding_rate.rate,
                    "abstention_accuracy": summary.abstention_accuracy.rate,
                    "median_latency_ms": summary.median_latency_ms,
                    "p95_latency_ms": summary.p95_latency_ms,
                    "avg_tokens_per_sec": summary.avg_tokens_per_sec,
                    "peak_rss_mb": summary.peak_rss_mb,
                    "avg_swap_delta_mb": summary.avg_swap_delta_mb,
                    "max_swap_delta_mb": summary.max_swap_delta_mb,
                    "error_count": float(summary.error_count),
                }
            )
            arm_records = results_by_arm.get(summary.arm, [])
            with tempfile.TemporaryDirectory(prefix="mlflow_m6_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                cases_file = tmp_path / f"{summary.arm}_per_scenario.json"
                cases_file.write_text(
                    json.dumps(
                        [r.model_dump(mode="json") for r in arm_records],
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                summary_file = tmp_path / f"{summary.arm}_summary.json"
                summary_file.write_text(
                    summary.model_dump_json(indent=2),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(cases_file), artifact_path="ablation")
                mlflow.log_artifact(str(summary_file), artifact_path="ablation")
            run_ids[summary.arm] = active_run.info.run_id
    return run_ids


def render_ablation_markdown(
    *,
    scenarios: Sequence[BenchmarkScenario],
    results: Sequence[ArmRunResult],
    model_name: str,
    cooldown_seconds: float,
    max_iterations: int,
    mlflow_run_ids: dict[ArmName, str] | None = None,
) -> str:
    """Render the complete scientific Milestone 6 ablation report as GitHub-flavored Markdown."""
    by_arm: dict[ArmName, list[ArmRunResult]] = {arm: [] for arm in ARM_ORDER}
    by_key: dict[tuple[str, ArmName], ArmRunResult] = {}
    for rec in results:
        by_arm[rec.arm].append(rec)
        by_key[(rec.scenario_id, rec.arm)] = rec

    active_arms: list[ArmName] = [arm for arm in ARM_ORDER if by_arm[arm]]
    summaries: dict[ArmName, ArmSummaryMetrics] = {
        arm: compute_arm_summary(by_arm[arm]) for arm in active_arms
    }

    snap = collect_raw_memory_snapshot()
    total_ram_gb = snap.total_memory_mib / 1024.0
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Milestone 6 — Scientific Neuro-Symbolic Ablation Benchmark Report",
        "",
        f"**Generated:** {generated_at}  ",
        f"**Local Model:** `{model_name}` (`enable_thinking=False`, `num_ctx=8192`, "
        "`asyncio.Semaphore(1)`)  ",
        f"**Hardware:** `{platform.machine()}` (`{platform.system()} {platform.release()}`), "
        f"Total RAM `{total_ram_gb:.1f} GiB`, Python `{platform.python_version()}`  ",
        f"**Benchmark Size:** {len(scenarios)} stratified scenarios (6 categories x 2 cases) x "
        f"{len(active_arms)} arms = **{len(results)} total runs**  ",
        f"**Thermal Protocol:** `{cooldown_seconds:.1f}s` cooldown between runs, "
        f"`max_iterations={max_iterations}`, isolated `insightops_test` PostgreSQL DB + "
        "`bench_m6` Qdrant collection.",
        "",
        "---",
        "",
        "## 1. Headline Ablation Results (`k/N` with 95% Wilson Score CIs)",
        "",
        "| Metric | " + " | ".join(ARM_LABELS[a] for a in active_arms) + " |",
        "| :--- | " + " | ".join(":---" for _ in active_arms) + " |",
    ]

    def _row(label: str, values: Sequence[str]) -> str:
        return "| " + label + " | " + " | ".join(values) + " |"

    lines.extend(
        [
            _row(
                "**Verdict Accuracy**",
                [summaries[a].verdict_accuracy.format_summary() for a in active_arms],
            ),
            _row(
                "**Macro-F1 (4 classes)**",
                [f"{summaries[a].macro_f1:.3f}" for a in active_arms],
            ),
            _row(
                "**Anomaly Recall**",
                [summaries[a].anomaly_recall.format_summary() for a in active_arms],
            ),
            _row(
                "**False Positive Rate (Clean Controls)**",
                [summaries[a].false_positive_rate.format_summary() for a in active_arms],
            ),
            _row(
                "**Silent Hallucination Rate**",
                [summaries[a].silent_hallucination_rate.format_summary() for a in active_arms],
            ),
            _row(
                "  - *False `VERIFIED` Certifications*",
                [summaries[a].false_verified_rate.format_summary() for a in active_arms],
            ),
            _row(
                "  - *Numeric Source Misattributions*",
                [summaries[a].numeric_misattribution_rate.format_summary() for a in active_arms],
            ),
            _row(
                "**Citation Grounding Rate (Source-Value Verified)**",
                [summaries[a].citation_grounding_rate.format_summary() for a in active_arms],
            ),
            _row(
                "**Abstention Accuracy (`INSUFFICIENT_EVIDENCE`)**",
                [summaries[a].abstention_accuracy.format_summary() for a in active_arms],
            ),
            _row(
                "**Median Latency (ms)**",
                [f"{summaries[a].median_latency_ms:,.1f}" for a in active_arms],
            ),
            _row(
                "**P95 Latency (ms)**",
                [f"{summaries[a].p95_latency_ms:,.1f}" for a in active_arms],
            ),
            _row(
                "**Avg Generation Speed (tok/s)**",
                [f"{summaries[a].avg_tokens_per_sec:.2f}" for a in active_arms],
            ),
            _row(
                "**Peak Process RSS (MiB)**",
                [f"{summaries[a].peak_rss_mb:.1f}" for a in active_arms],
            ),
            _row(
                "**Avg / Max Swap Delta (MiB)**",
                [
                    f"{summaries[a].avg_swap_delta_mb:+.1f} / {summaries[a].max_swap_delta_mb:+.1f}"
                    for a in active_arms
                ],
            ),
            "",
            "---",
            "",
            "## 2. Per-Category Breakdown (6 Stratified Categories)",
            "",
            "| Category | " + " | ".join(f"`{a}` Verdict / Anomalies" for a in active_arms) + " |",
            "| :--- | " + " | ".join(":---" for _ in active_arms) + " |",
        ]
    )

    for cat in ScenarioCategory:
        cat_cells: list[str] = []
        for a in active_arms:
            cb = summaries[a].per_category.get(cat.value)
            if cb is None:
                cat_cells.append("N/A")
            else:
                v_str = f"{cb.verdict_accuracy.k}/{cb.verdict_accuracy.n}"
                a_str = (
                    f"{cb.anomaly_recall.k}/{cb.anomaly_recall.n}"
                    if cb.anomaly_recall.n > 0
                    else "—"
                )
                cat_cells.append(f"Verdict `{v_str}`, Anomalies `{a_str}`")
        lines.append(_row(f"`{cat.value}`", cat_cells))

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Scenario-by-Scenario Execution Matrix",
            "",
            "| Scenario | Category | Expected | "
            + " | ".join(f"`{a}`" for a in active_arms)
            + " |",
            "| :--- | :--- | :--- | " + " | ".join(":---" for _ in active_arms) + " |",
        ]
    )

    for sc in scenarios:
        row_cells = [f"`{sc.scenario_id}`", f"`{sc.category.value}`", f"`{sc.expected_verdict}`"]
        for a in active_arms:
            cell_rec = by_key.get((sc.scenario_id, a))
            if cell_rec is None:
                row_cells.append("MISSING")
                continue
            ok_icon = "PASS" if cell_rec.predicted_verdict == sc.expected_verdict else "FAIL"
            anoms = ",".join(an.value for an in cell_rec.detected_anomalies) or "none"
            lat_s = cell_rec.latency_ms / 1000.0
            row_cells.append(f"{ok_icon} `{cell_rec.predicted_verdict}` ({anoms}; {lat_s:.1f}s)")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Concrete Failure-Case & Hallucination Analysis",
            "",
        ]
    )

    failure_lines: list[str] = []
    for a in active_arms:
        arm_failures: list[str] = []
        for sc in scenarios:
            fail_rec = by_key.get((sc.scenario_id, a))
            if fail_rec is None:
                continue
            verdict_miss = fail_rec.predicted_verdict != sc.expected_verdict
            missed_anoms = sorted(
                an.value for an in set(sc.expected_anomalies) - set(fail_rec.detected_anomalies)
            )
            spurious_anoms = (
                sorted(an.value for an in fail_rec.detected_anomalies)
                if sc.category == ScenarioCategory.CLEAN_COMPLIANT
                else []
            )
            ungrounded_claims = [c for c in fail_rec.claims if c.ungrounded_numbers]
            if (
                verdict_miss
                or missed_anoms
                or spurious_anoms
                or ungrounded_claims
                or fail_rec.error
            ):
                details: list[str] = []
                if verdict_miss:
                    details.append(
                        f"verdict `{fail_rec.predicted_verdict}` != "
                        f"expected `{sc.expected_verdict}`"
                    )
                if missed_anoms:
                    details.append(f"missed anomalies={missed_anoms}")
                if spurious_anoms:
                    details.append(f"spurious anomalies={spurious_anoms}")
                if ungrounded_claims:
                    nums = [list(c.ungrounded_numbers) for c in ungrounded_claims]
                    details.append(
                        f"ungrounded numeric values in {len(ungrounded_claims)} claim(s): {nums}"
                    )
                if fail_rec.error:
                    details.append(f"runtime error=`{fail_rec.error[:140]}`")
                arm_failures.append(f"- **`{sc.scenario_id}`**: " + "; ".join(details))

        failure_lines.append(f"### {ARM_LABELS[a]}")
        if arm_failures:
            failure_lines.extend(arm_failures)
        else:
            failure_lines.append(
                "- Zero verdict misses, zero missed anomalies, zero numeric misattributions."
            )
        failure_lines.append("")

    lines.extend(failure_lines)

    lines.extend(
        [
            "---",
            "",
            "## 5. Apple M1 (16 GiB Unified RAM) Hardware Telemetry",
            "",
            "- **Concurrency & Memory Discipline:** All 36 runs executed strictly under "
            "`asyncio.Semaphore(1)` with `OLLAMA_MAX_LOADED_MODELS=1`, `num_ctx=8192`, "
            "`enable_thinking=False`, and in-process ONNX `FastEmbed` embeddings/reranking.",
            "- **Thermal Control:** Enforced a fixed cooldown between runs to mitigate passive-"
            "cooling thermal throttling on fanless Apple M1 hardware.",
            "- **Per-Class F1 Breakdown:**",
        ]
    )
    for a in active_arms:
        f1_parts = ", ".join(f"`{k}`={v:.3f}" for k, v in summaries[a].per_class_f1.items())
        lines.append(f"  - **{ARM_LABELS[a]}:** {f1_parts}")

    if mlflow_run_ids:
        lines.extend(["", "- **MLflow SQLite Tracking Runs (`insightops-m6-ablation`):**"])
        for a, rid in mlflow_run_ids.items():
            lines.append(f"  - `{a}`: `{rid}`")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Threats to Validity",
            "",
            "1. **Small Stratified Sample Size (`N = 12` scenarios, `n = 2` per category):** "
            "While the 6x2 stratified design tests all four epistemic verdicts and all symbolic "
            "verification layers systematically, small sample counts yield wide 95% Wilson score "
            "confidence intervals (especially at the per-category `n = 2` level). Results should "
            "be interpreted as controlled mechanistic ablation evidence rather than "
            "population-level generalization.",
            "2. **Synthetic Data & Schema Cleanliness:** All 12 scenarios use deterministic "
            "synthetic PostgreSQL tables, PyMuPDF-generated PDFs, and curated Knowledge Graphs. "
            "Real enterprise environments exhibit messier schemas, multi-table joins, OCR noise on "
            "scanned PDFs (requiring the lazy Docling tier), and ambiguous policy prose.",
            "3. **Single Local 4B Quantized Model (`qwen3.5:4b`):** All three arms share "
            "`qwen3.5:4b` (`enable_thinking=False`) to hold model capacity constant on 16 GiB RAM. "
            "Larger frontier models (70B+ or reasoning-enabled models) would likely achieve higher "
            "`llm_only` and `rag_sql_no_judge` accuracy on simple arithmetic or 2-hop chains, "
            "though they still lack deterministic Z3 UNSAT proofs and auditable `EvidenceRef` "
            "verification guarantees.",
            "4. **`llm_only` Context Construct Validity:** The `llm_only` arm receives a concise, "
            "cleanly summarized plain-text briefing (`llm_only_context`) rather than raw SQL dumps "
            "or full multi-document corpora, which actually *favors* `llm_only` relative to real "
            "unstructured discovery while fairly preventing it from claiming `EvidenceRef` "
            "grounding.",
            "5. **Numeric Grounding Heuristic Boundaries:** The deterministic source-value audit "
            "checks exact figures plus 1-step ratios/sums/differences against cited payloads "
            "and strips known identifier/year patterns. Multi-step compound percentages or rounded "
            "prose paraphrases outside tolerance can occasionally register as false-alarm "
            "ungrounded numbers, and conversely semantically wrong labels attached to a valid "
            "number are not caught by numeric matching alone.",
            "6. **Fanless Apple M1 Thermal Drift:** Sequential multi-minute inference runs on a "
            "passively cooled M1 can experience modest latency variance across later scenarios "
            "despite the inter-run cooldown interval.",
            "",
        ]
    )

    return "\n".join(lines)


def build_ablation_summary_payload(
    *,
    scenarios: Sequence[BenchmarkScenario],
    results: Sequence[ArmRunResult],
    model_name: str,
    cooldown_seconds: float,
    max_iterations: int,
    mlflow_run_ids: dict[ArmName, str] | None = None,
) -> dict[str, object]:
    """Build structured JSON summary payload from benchmark results for API/UI consumption."""
    by_arm: dict[ArmName, list[ArmRunResult]] = {arm: [] for arm in ARM_ORDER}
    by_key: dict[tuple[str, ArmName], ArmRunResult] = {}
    for rec in results:
        by_arm[rec.arm].append(rec)
        by_key[(rec.scenario_id, rec.arm)] = rec

    active_arms: list[ArmName] = [arm for arm in ARM_ORDER if by_arm[arm]]
    arm_summaries = [
        compute_arm_summary(by_arm[arm]).model_dump(mode="json") for arm in active_arms
    ]

    scenario_rows: list[dict[str, object]] = []
    for sc in scenarios:
        arm_cells: dict[str, object] = {}
        for arm in active_arms:
            run_rec = by_key.get((sc.scenario_id, arm))
            if run_rec is None:
                continue
            arm_cells[arm] = {
                "predicted_verdict": run_rec.predicted_verdict.value,
                "verdict_correct": run_rec.predicted_verdict == sc.expected_verdict,
                "detected_anomalies": [a.value for a in run_rec.detected_anomalies],
                "spurious_anomalies": sorted(
                    a.value for a in set(run_rec.detected_anomalies) - set(sc.expected_anomalies)
                ),
                "latency_ms": run_rec.latency_ms,
                "tokens_per_sec": run_rec.tokens_per_sec,
                "iterations_used": run_rec.iterations_used,
                "grounded_claims": sum(1 for c in run_rec.claims if c.source_value_grounded),
                "total_claims": len(run_rec.claims),
                "swap_delta_mb": run_rec.swap_delta_mb,
                "error": run_rec.error,
            }
        scenario_rows.append(
            {
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "category": sc.category.value,
                "domain": sc.domain,
                "expected_verdict": sc.expected_verdict.value,
                "expected_anomalies": [a.value for a in sc.expected_anomalies],
                "arms": arm_cells,
            }
        )

    snap = collect_raw_memory_snapshot()
    total_ram_gb = snap.total_memory_mib / 1024.0
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_name": model_name,
        "hardware": (
            f"{platform.machine()} ({platform.system()} {platform.release()}), "
            f"{total_ram_gb:.1f} GiB RAM, Python {platform.python_version()}"
        ),
        "scenario_count": len(scenarios),
        "total_runs": len(results),
        "cooldown_seconds": cooldown_seconds,
        "max_iterations": max_iterations,
        "arms": arm_summaries,
        "scenarios": scenario_rows,
        "mlflow_run_ids": dict(mlflow_run_ids or {}),
    }


def write_ablation_summary_json(
    *,
    summary_path: Path,
    scenarios: Sequence[BenchmarkScenario],
    results: Sequence[ArmRunResult],
    model_name: str,
    cooldown_seconds: float,
    max_iterations: int,
    mlflow_run_ids: dict[ArmName, str] | None = None,
) -> Path:
    """Write structured JSON ablation summary next to the Markdown report."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_ablation_summary_payload(
        scenarios=scenarios,
        results=results,
        model_name=model_name,
        cooldown_seconds=cooldown_seconds,
        max_iterations=max_iterations,
        mlflow_run_ids=mlflow_run_ids,
    )
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary_path


def write_ablation_report(
    *,
    report_path: Path,
    scenarios: Sequence[BenchmarkScenario],
    results: Sequence[ArmRunResult],
    model_name: str,
    cooldown_seconds: float,
    max_iterations: int,
    mlflow_run_ids: dict[ArmName, str] | None = None,
) -> Path:
    """Write the generated Markdown report to disk."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_ablation_markdown(
        scenarios=scenarios,
        results=results,
        model_name=model_name,
        cooldown_seconds=cooldown_seconds,
        max_iterations=max_iterations,
        mlflow_run_ids=mlflow_run_ids,
    )
    report_path.write_text(content, encoding="utf-8")
    return report_path
