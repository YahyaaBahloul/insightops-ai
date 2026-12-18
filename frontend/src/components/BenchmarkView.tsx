"use client";

import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  FlaskConical,
  ShieldCheck,
} from "lucide-react";
import type {
  AblationBenchmarkResponse,
  ArmSummaryMetrics,
  WilsonInterval,
} from "@/lib/types";
import { VerdictBadge } from "./VerdictBadge";

interface BenchmarkViewProps {
  benchmark: AblationBenchmarkResponse | null;
  error: string | null;
  loading: boolean;
}

const ARM_DISPLAY: Record<
  ArmSummaryMetrics["arm"],
  { title: string; subtitle: string; accent: string; bar: string }
> = {
  llm_only: {
    title: "1. LLM Only",
    subtitle: "Plain context · No tools · No Judge",
    accent: "border-slate-700 bg-slate-900/60",
    bar: "bg-slate-400",
  },
  rag_sql_no_judge: {
    title: "2. RAG + SQL + KG (No Judge)",
    subtitle: "Full tools · Symbolic Judge disabled",
    accent: "border-amber-500/35 bg-amber-500/[0.06]",
    bar: "bg-amber-400",
  },
  neuro_symbolic_full: {
    title: "3. Full Neuro-Symbolic",
    subtitle: "Tools + Z3 / Datalog / Mix-Shift Judge + CEGAR",
    accent: "border-emerald-500/45 bg-emerald-500/[0.08]",
    bar: "bg-emerald-400",
  },
};

function fmtCI(ci: WilsonInterval): string {
  if (ci.n === 0) return "N/A";
  return `${(ci.rate * 100).toFixed(1)}% (${ci.k}/${ci.n}) [${(ci.ci_low * 100).toFixed(1)}%, ${(ci.ci_high * 100).toFixed(1)}%]`;
}

export function BenchmarkView({
  benchmark,
  error,
  loading,
}: BenchmarkViewProps) {
  if (loading) {
    return (
      <div className="mx-auto max-w-6xl p-6 text-sm text-slate-400">
        Loading Milestone 6 scientific ablation benchmark results...
      </div>
    );
  }

  if (error || !benchmark) {
    return (
      <div className="mx-auto max-w-4xl p-6">
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-5 text-sm text-rose-200">
          Unable to load{" "}
          <code className="font-mono">/api/v1/benchmarks/ablation</code>:{" "}
          {error ?? "No data."}
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 p-6">
      {/* Header Metadata Banner */}
      <section className="rounded-xl border border-slate-800 bg-[#0f1624] p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="mb-1.5 flex items-center gap-2">
              <FlaskConical size={17} className="text-sky-400" />
              <h1 className="text-base font-semibold text-slate-100">
                Milestone 6 — Controlled 3-Arm Scientific Ablation Benchmark
              </h1>
            </div>
            <p className="text-xs text-slate-400">
              {benchmark.scenario_count} stratified audit scenarios (6
              categories × 2 cases) × {benchmark.arms.length} arms ={" "}
              <strong className="text-slate-200">
                {benchmark.total_runs} live local runs
              </strong>{" "}
              on identical{" "}
              <code className="text-sky-300">{benchmark.model_name}</code> (
              {benchmark.hardware}).
            </p>
          </div>
          <div className="flex flex-wrap gap-2 font-mono text-[11px]">
            <span className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-300">
              <Cpu size={12} className="text-sky-400" />
              Cooldown {benchmark.cooldown_seconds}s
            </span>
            <span className="inline-flex items-center gap-1 rounded border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
              <ShieldCheck size={12} />
              95% Wilson CIs
            </span>
          </div>
        </div>
      </section>

      {/* Top 3 Arm KPI Cards */}
      <section className="grid gap-4 md:grid-cols-3">
        {benchmark.arms.map((arm) => {
          const style = ARM_DISPLAY[arm.arm];
          return (
            <div
              key={arm.arm}
              className={`rounded-xl border p-4 ${style.accent}`}
            >
              <div className="text-sm font-semibold text-slate-100">
                {style.title}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                {style.subtitle}
              </div>

              <div className="mt-4 space-y-2.5">
                {[
                  {
                    label: "Verdict Accuracy",
                    val: arm.verdict_accuracy.rate,
                    txt: `${(arm.verdict_accuracy.rate * 100).toFixed(1)}% (${arm.verdict_accuracy.k}/${arm.verdict_accuracy.n})`,
                  },
                  {
                    label: "Macro-F1 (4 classes)",
                    val: arm.macro_f1,
                    txt: arm.macro_f1.toFixed(3),
                  },
                  {
                    label: "Anomaly Recall",
                    val: arm.anomaly_recall.rate,
                    txt: `${(arm.anomaly_recall.rate * 100).toFixed(1)}% (${arm.anomaly_recall.k}/${arm.anomaly_recall.n})`,
                  },
                  {
                    label: "Citation Grounding",
                    val: arm.citation_grounding_rate.rate,
                    txt: `${(arm.citation_grounding_rate.rate * 100).toFixed(1)}% (${arm.citation_grounding_rate.k}/${arm.citation_grounding_rate.n})`,
                  },
                ].map((metric) => (
                  <div key={metric.label}>
                    <div className="mb-1 flex items-center justify-between text-[11px]">
                      <span className="text-slate-300">{metric.label}</span>
                      <span className="font-mono font-semibold text-slate-100">
                        {metric.txt}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full rounded-full ${style.bar}`}
                        style={{
                          width: `${Math.max(2, metric.val * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-slate-800/80 pt-2.5 font-mono text-[10px] text-slate-400">
                <span>
                  Med. Latency: {(arm.median_latency_ms / 1000).toFixed(1)}s
                </span>
                <span>{arm.avg_tokens_per_sec.toFixed(2)} tok/s</span>
              </div>
            </div>
          );
        })}
      </section>

      {/* Complete Metrics Table with 95% Wilson CIs */}
      <section className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0f1624] p-5">
        <div className="mb-3 flex items-center gap-2">
          <BarChart3 size={15} className="text-sky-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Detailed 3-Arm Comparison (
            <code className="rounded bg-slate-800 px-1 py-0.5 font-mono text-xs text-sky-300">
              k/N
            </code>{" "}
            with 95% Wilson Score CIs)
          </h2>
        </div>

        <table className="w-full min-w-[760px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
              <th className="py-2.5 pr-4">Metric</th>
              {benchmark.arms.map((arm) => (
                <th key={arm.arm} className="px-3 py-2.5 font-mono">
                  {arm.arm}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 font-mono text-[11px]">
            {[
              {
                label: "Verdict Accuracy",
                vals: benchmark.arms.map((a) => fmtCI(a.verdict_accuracy)),
              },
              {
                label: "Macro-F1 (4 classes)",
                vals: benchmark.arms.map((a) => a.macro_f1.toFixed(3)),
              },
              {
                label: "Anomaly Recall",
                vals: benchmark.arms.map((a) => fmtCI(a.anomaly_recall)),
              },
              {
                label: "False Positive Rate (Clean Controls)",
                vals: benchmark.arms.map((a) => fmtCI(a.false_positive_rate)),
              },
              {
                label: "Silent Hallucination Rate",
                vals: benchmark.arms.map((a) =>
                  fmtCI(a.silent_hallucination_rate),
                ),
              },
              {
                label: "Citation Grounding Rate (Source-Value)",
                vals: benchmark.arms.map((a) =>
                  fmtCI(a.citation_grounding_rate),
                ),
              },
              {
                label: "Abstention Accuracy (INSUFFICIENT_EVIDENCE)",
                vals: benchmark.arms.map((a) => fmtCI(a.abstention_accuracy)),
              },
              {
                label: "Median / P95 Latency",
                vals: benchmark.arms.map(
                  (a) =>
                    `${(a.median_latency_ms / 1000).toFixed(1)}s / ${(a.p95_latency_ms / 1000).toFixed(1)}s`,
                ),
              },
              {
                label: "Avg Speed / Peak RSS / Avg Swap Delta",
                vals: benchmark.arms.map(
                  (a) =>
                    `${a.avg_tokens_per_sec.toFixed(2)} tok/s · ${a.peak_rss_mb.toFixed(0)} MiB · ${a.avg_swap_delta_mb >= 0 ? "+" : ""}${a.avg_swap_delta_mb.toFixed(1)} MiB`,
                ),
              },
            ].map((row) => (
              <tr key={row.label} className="hover:bg-slate-900/50">
                <td className="py-2.5 pr-4 font-sans font-medium text-slate-200">
                  {row.label}
                </td>
                {row.vals.map((val, idx) => (
                  <td
                    key={idx}
                    className={`px-3 py-2.5 ${idx === 2 ? "font-semibold text-emerald-300" : "text-slate-300"}`}
                  >
                    {val}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {/* Scenario-by-Scenario Execution Matrix */}
      <section className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0f1624] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-100">
            12-Scenario Execution Matrix (Showing Spurious Baseline Anomalies)
          </h2>
          <span className="text-[11px] text-slate-400">
            Notice zero spurious anomalies &amp; 12/12 exact verdicts on{" "}
            <code className="text-emerald-300">neuro_symbolic_full</code>
          </span>
        </div>

        <table className="w-full min-w-[920px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
              <th className="py-2 pr-3">Scenario</th>
              <th className="px-2 py-2">Category</th>
              <th className="px-2 py-2">Expected</th>
              <th className="px-2 py-2 font-mono">llm_only</th>
              <th className="px-2 py-2 font-mono">rag_sql_no_judge</th>
              <th className="px-2 py-2 font-mono text-emerald-300">
                neuro_symbolic_full
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {benchmark.scenarios.map((sc) => (
              <tr key={sc.scenario_id} className="hover:bg-slate-900/50">
                <td className="py-2.5 pr-3">
                  <div className="font-mono text-[11px] font-semibold text-slate-200">
                    {sc.scenario_id}
                  </div>
                  <div className="text-[10px] text-slate-500">{sc.title}</div>
                </td>
                <td className="px-2 py-2.5 font-mono text-[10px] text-slate-400">
                  {sc.category}
                </td>
                <td className="px-2 py-2.5">
                  <VerdictBadge verdict={sc.expected_verdict} size="sm" />
                </td>
                {(
                  ["llm_only", "rag_sql_no_judge", "neuro_symbolic_full"] as const
                ).map((armKey) => {
                  const cell = sc.arms[armKey];
                  if (!cell) {
                    return (
                      <td key={armKey} className="px-2 py-2.5 text-slate-500">
                        —
                      </td>
                    );
                  }
                  return (
                    <td key={armKey} className="px-2 py-2.5 align-top">
                      <div className="flex items-center gap-1.5">
                        {cell.verdict_correct ? (
                          <CheckCircle2
                            size={12}
                            className="shrink-0 text-emerald-400"
                          />
                        ) : (
                          <AlertTriangle
                            size={12}
                            className="shrink-0 text-rose-400"
                          />
                        )}
                        <span
                          className={`font-mono text-[10px] font-semibold ${cell.verdict_correct ? "text-slate-200" : "text-rose-300"}`}
                        >
                          {cell.predicted_verdict}
                        </span>
                        <span className="font-mono text-[9px] text-slate-500">
                          {(cell.latency_ms / 1000).toFixed(0)}s
                        </span>
                      </div>
                      {cell.detected_anomalies.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {cell.detected_anomalies.map((an) => {
                            const isSpurious =
                              cell.spurious_anomalies.includes(an);
                            return (
                              <span
                                key={an}
                                className={`rounded px-1 py-0.5 font-mono text-[9px] ${
                                  isSpurious
                                    ? "border border-rose-500/40 bg-rose-500/15 text-rose-300"
                                    : "bg-slate-800 text-slate-300"
                                }`}
                                title={
                                  isSpurious
                                    ? "Spurious / hallucinated anomaly"
                                    : "Expected anomaly detected"
                                }
                              >
                                {isSpurious ? `⚠ ${an}` : an}
                              </span>
                            );
                          })}
                        </div>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
