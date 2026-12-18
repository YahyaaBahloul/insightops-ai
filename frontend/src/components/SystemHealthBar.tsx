"use client";

import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  RefreshCw,
  Scale,
  Server,
} from "lucide-react";
import type { ReadinessResponse, SystemDiagnosticsReport } from "@/lib/types";

export type WorkspaceTab = "workspace" | "benchmark";

interface SystemHealthBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  readiness: ReadinessResponse | null;
  diagnostics: SystemDiagnosticsReport | null;
  loading: boolean;
  onRefresh: () => void;
}

export function SystemHealthBar({
  activeTab,
  onSelectTab,
  readiness,
  diagnostics,
  loading,
  onRefresh,
}: SystemHealthBarProps) {
  const pgOk = readiness?.checks.postgres?.healthy ?? false;
  const qdrantOk = readiness?.checks.qdrant?.healthy ?? false;
  const snap = diagnostics?.snapshot;
  const availGb = snap ? (snap.available_memory_mib / 1024).toFixed(1) : "—";
  const totalGb = snap ? (snap.total_memory_mib / 1024).toFixed(0) : "16";
  const swapGb = snap ? (snap.swap_used_mib / 1024).toFixed(1) : "—";
  const pressure = diagnostics?.pressure_status ?? "healthy";

  const pressureColor =
    pressure === "healthy"
      ? "text-emerald-300 border-emerald-500/30 bg-emerald-500/10"
      : pressure === "elevated_swap"
        ? "text-amber-300 border-amber-500/30 bg-amber-500/10"
        : "text-rose-300 border-rose-500/30 bg-rose-500/10";

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#0b101d]/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        {/* Left: Brand & Mode Switcher */}
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-500/40 bg-sky-500/15 text-sky-300">
              <Scale size={17} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-100">
                  InsightOps AI
                </span>
                <span className="rounded border border-slate-700 bg-slate-800/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  NEURO-SYMBOLIC
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Le Détective (Neural) · Le Juge (Z3 / Datalog / Accounting)
              </p>
            </div>
          </div>

          <nav
            aria-label="Primary Workspace Views"
            className="flex items-center rounded-lg border border-slate-800 bg-slate-900/90 p-0.5"
          >
            <button
              type="button"
              onClick={() => onSelectTab("workspace")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeTab === "workspace"
                  ? "bg-sky-500/20 text-sky-200 ring-1 ring-inset ring-sky-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Scale size={13} />
              <span>Audit Workspace</span>
            </button>
            <button
              type="button"
              onClick={() => onSelectTab("benchmark")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeTab === "benchmark"
                  ? "bg-sky-500/20 text-sky-200 ring-1 ring-inset ring-sky-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 size={13} />
              <span>Scientific Benchmark (M6)</span>
            </button>
          </nav>
        </div>

        {/* Right: Live M1 Hardware & Infrastructure Telemetry */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span
            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 ${
              pgOk
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/30 bg-rose-500/10 text-rose-300"
            }`}
            title={readiness?.checks.postgres?.detail ?? "PostgreSQL status"}
          >
            <Database size={12} />
            <span>PG {pgOk ? "OK" : "DOWN"}</span>
          </span>

          <span
            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 ${
              qdrantOk
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/30 bg-rose-500/10 text-rose-300"
            }`}
            title={readiness?.checks.qdrant?.detail ?? "Qdrant status"}
          >
            <Server size={12} />
            <span>Qdrant {qdrantOk ? "OK" : "DOWN"}</span>
          </span>

          <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-700/80 bg-slate-900/80 px-2 py-1 text-slate-300">
            <Cpu size={12} className="text-sky-400" />
            <span>
              {snap?.machine_arch ?? "arm64"} · {availGb}/{totalGb} GiB free
            </span>
          </span>

          <span
            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 ${pressureColor}`}
            title={`Memory pressure: ${pressure}`}
          >
            <Activity size={12} />
            <span>
              Swap {swapGb} GiB ({pressure})
            </span>
          </span>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-slate-300 transition hover:border-slate-600 hover:text-white disabled:opacity-50"
            title="Refresh system health & history"
          >
            <RefreshCw size={12} className={loading ? "animate-spin" : ""} />
          </button>
        </div>
      </div>
    </header>
  );
}
