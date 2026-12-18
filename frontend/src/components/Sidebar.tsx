"use client";

import { useEffect, useState } from "react";
import {
  Clock,
  FileSearch,
  History,
  Loader2,
  Play,
  Sparkles,
} from "lucide-react";
import type { InvestigationSummaryItem } from "@/lib/types";
import { VerdictBadge } from "./VerdictBadge";

interface SidebarProps {
  history: InvestigationSummaryItem[];
  totalHistory: number;
  selectedId: string | null;
  question: string;
  onQuestionChange: (value: string) => void;
  maxIterations: number;
  onMaxIterationsChange: (value: number) => void;
  onSelectInvestigation: (id: string) => void;
  onLaunchInvestigation: (question: string, maxIterations: number) => Promise<void>;
  launching: boolean;
  launchError: string | null;
}

export const PRESET_PROMPTS: { label: string; tag: string; question: string }[] = [
  {
    label: "France Travail Q3 & Dossier FT-2026-8841",
    tag: "3-Anomaly Audit",
    question:
      "Audit France Travail Q3 2026 regional placement performance and verify compliance and governance for subsidy dossier FT-2026-8841 (Atelier Nordique SAS).",
  },
  {
    label: "Regional Placement Simpson's Paradox",
    tag: "Mix-Shift",
    question:
      "Verify whether France Travail regional job placement efficiency actually deteriorated in Q3 2026 across Ile-de-France and Hauts-de-France or if the national drop is a Simpson's Paradox mix-shift.",
  },
  {
    label: "Governance Conflict-of-Interest Chain",
    tag: "Datalog KG",
    question:
      "Verify governance integrity and check for transitive conflicts of interest between Jean-Luc Moreau, FormaPro Formation SAS, and Atelier Nordique SAS.",
  },
];

function formatShortTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function Sidebar({
  history,
  totalHistory,
  selectedId,
  question,
  onQuestionChange,
  maxIterations,
  onMaxIterationsChange,
  onSelectInvestigation,
  onLaunchInvestigation,
  launching,
  launchError,
}: SidebarProps) {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!launching) {
      setElapsedSec(0);
      return;
    }
    const started = Date.now();
    const timer = window.setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [launching]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || launching) return;
    await onLaunchInvestigation(trimmed, maxIterations);
  }

  return (
    <aside className="flex h-full flex-col border-r border-slate-800/90 bg-[#0c1220]">
      {/* Investigation Launcher */}
      <div className="border-b border-slate-800/90 p-3.5">
        <div className="mb-2 flex items-center justify-between gap-2">
          <h2 className="flex items-center gap-1.5 whitespace-nowrap text-xs font-semibold uppercase tracking-wider text-slate-300">
            <FileSearch size={14} className="shrink-0 text-sky-400" />
            <span>Launch Audit</span>
          </h2>
          <span className="truncate rounded border border-slate-800 bg-slate-900/80 px-1.5 py-0.5 font-mono text-[9.5px] text-slate-400">
            POST /api/v1/investigations
          </span>
        </div>

        <form onSubmit={handleSubmit} className="space-y-2">
          <label htmlFor="audit-question-input" className="sr-only">
            Audit investigation question
          </label>
          <textarea
            id="audit-question-input"
            name="question"
            value={question}
            onChange={(e) => onQuestionChange(e.target.value)}
            rows={3}
            placeholder="Enter a structured audit or compliance question..."
            disabled={launching}
            className="w-full resize-none rounded-lg border border-slate-700/80 bg-[#090d16] p-2 text-xs leading-relaxed text-slate-100 placeholder:text-slate-500 focus:border-sky-500/70 focus:outline-none disabled:opacity-60"
          />

          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="max-cegar-iters"
              className="flex items-center gap-2 text-[11px] text-slate-400"
            >
              <span>Max CEGAR Iters</span>
              <select
                id="max-cegar-iters"
                name="max_iterations"
                value={maxIterations}
                onChange={(e) => onMaxIterationsChange(Number(e.target.value))}
                disabled={launching}
                className="rounded border border-slate-700 bg-[#090d16] px-2 py-1 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
              >
                {[1, 2, 3, 4, 6].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="submit"
              disabled={launching || question.trim().length < 3}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {launching ? (
                <>
                  <Loader2 size={13} className="animate-spin" />
                  <span>Running ({elapsedSec}s)</span>
                </>
              ) : (
                <>
                  <Play size={12} fill="currentColor" />
                  <span>Run Audit</span>
                </>
              )}
            </button>
          </div>

          {launching && (
            <div className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2.5 py-2 text-[11px] text-sky-200">
              <div className="flex items-center justify-between font-mono">
                <span>Local qwen3.5:4b · Semaphore(1)</span>
                <span>{elapsedSec}s elapsed</span>
              </div>
              <p className="mt-1 text-[10px] text-sky-300/80">
                Executing Detective → SafeSQL / Qdrant / KG → Symbolic Judge (Z3
                + Datalog + Mix-Shift)...
              </p>
            </div>
          )}

          {launchError && (
            <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-2 text-[11px] text-rose-200">
              {launchError}
            </div>
          )}
        </form>

        {/* Preset Audit Prompts */}
        <div className="mt-2.5">
          <div className="mb-1 flex items-center gap-1 text-[10px] font-medium uppercase tracking-wider text-slate-500">
            <Sparkles size={11} />
            <span>One-Click Audit Presets</span>
          </div>
          <div className="space-y-1">
            {PRESET_PROMPTS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                disabled={launching}
                onClick={() => onQuestionChange(preset.question)}
                className="flex w-full items-center justify-between rounded-md border border-slate-800 bg-slate-900/60 px-2.5 py-1 text-left text-[11px] text-slate-300 transition hover:border-sky-500/40 hover:bg-slate-800/80 hover:text-white disabled:opacity-50"
              >
                <span className="truncate pr-2">{preset.label}</span>
                <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[9px] text-sky-300">
                  {preset.tag}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Persisted Investigation History */}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex items-center justify-between border-b border-slate-800/70 px-4 py-2.5">
          <h2 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <History size={13} className="text-slate-400" />
            <span>Persisted Audits</span>
          </h2>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
            {totalHistory}
          </span>
        </div>

        <div className="flex-1 space-y-1.5 overflow-y-auto p-3">
          {history.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
              No persisted investigations in PostgreSQL yet. Launch a preset
              above or run{" "}
              <code className="text-slate-300">run_demo_investigation.py</code>.
            </div>
          ) : (
            history.map((item) => {
              const active = item.investigation_id === selectedId;
              return (
                <button
                  key={item.investigation_id}
                  type="button"
                  onClick={() => onSelectInvestigation(item.investigation_id)}
                  className={`w-full rounded-lg border p-2.5 text-left transition ${
                    active
                      ? "border-sky-500/60 bg-sky-500/10 ring-1 ring-inset ring-sky-500/25"
                      : "border-slate-800/80 bg-slate-900/40 hover:border-slate-700 hover:bg-slate-900/80"
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <VerdictBadge verdict={item.final_verdict} size="sm" />
                    <span className="inline-flex items-center gap-1 font-mono text-[10px] text-slate-500">
                      <Clock size={10} />
                      {formatShortTime(item.created_at)}
                    </span>
                  </div>
                  <p className="line-clamp-2 text-xs leading-snug text-slate-200">
                    {item.question}
                  </p>
                  <div className="mt-2 flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-400">
                    <span>
                      iter {item.iterations_used}/{item.max_iterations}
                    </span>
                    {item.contradiction_count > 0 && (
                      <span className="text-rose-300">
                        {item.contradiction_count} contr.
                      </span>
                    )}
                    {item.counterexample_count > 0 && (
                      <span className="text-amber-300">
                        {item.counterexample_count} proof(s)
                      </span>
                    )}
                    <span className="text-sky-300/80">
                      {item.evidence_count} ref(s)
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
