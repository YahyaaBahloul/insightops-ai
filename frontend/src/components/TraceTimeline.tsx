"use client";

import {
  Brain,
  Database,
  FileText,
  GitFork,
  RotateCcw,
  Scale,
  Sparkles,
  Wrench,
} from "lucide-react";
import type { AuditTraceStep } from "@/lib/types";

interface TraceTimelineProps {
  steps: AuditTraceStep[];
  repairFeedback: string[];
}

function classifyStep(step: AuditTraceStep): {
  label: string;
  tone: string;
  icon: "detective" | "sql" | "doc" | "kg" | "judge" | "synth" | "tool";
} {
  if (step.actor === "symbolic_judge") {
    return {
      label: "Symbolic Judge",
      tone: "border-emerald-500/40 bg-emerald-500/12 text-emerald-200",
      icon: "judge",
    };
  }
  if (step.actor === "tool:sql_query") {
    return {
      label: "SafeSQL Tool",
      tone: "border-sky-500/35 bg-sky-500/12 text-sky-200",
      icon: "sql",
    };
  }
  if (step.actor === "tool:document_search") {
    return {
      label: "Hybrid RAG Tool",
      tone: "border-violet-500/35 bg-violet-500/12 text-violet-200",
      icon: "doc",
    };
  }
  if (step.actor === "tool:kg_traverse") {
    return {
      label: "KG Traversal Tool",
      tone: "border-amber-500/35 bg-amber-500/12 text-amber-200",
      icon: "kg",
    };
  }
  if (step.actor === "synthesis_officer") {
    return {
      label: "Synthesis Officer",
      tone: "border-indigo-500/40 bg-indigo-500/12 text-indigo-200",
      icon: "synth",
    };
  }
  if (step.actor.startsWith("neural_")) {
    return {
      label:
        step.actor === "neural_detective"
          ? "Neural Detective"
          : "Neural Analyst",
      tone: "border-cyan-500/35 bg-cyan-500/10 text-cyan-200",
      icon: "detective",
    };
  }
  return {
    label: step.actor,
    tone: "border-slate-700 bg-slate-800/80 text-slate-300",
    icon: "tool",
  };
}

function renderInlineCode(text: string) {
  const parts = text.split(/(`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-800/90 px-1 py-0.5 font-mono text-[11px] text-sky-200"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

export function TraceTimeline({ steps, repairFeedback }: TraceTimelineProps) {
  let prevIter = -1;

  return (
    <section className="min-w-0 rounded-xl border border-slate-800/90 bg-[#0f1624] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
        <h2 className="text-sm font-semibold text-slate-100">
          Step-by-Step Neuro-Symbolic Audit Trace
        </h2>
        <span className="font-mono text-[11px] text-slate-400">
          {steps.length} recorded step(s)
        </span>
      </div>

      <div className="space-y-3">
        {steps.map((step) => {
          const meta = classifyStep(step);
          const showIterHeader = step.iteration !== prevIter;
          prevIter = step.iteration;
          const isSkippedDup = step.action === "tool_skipped_duplicate";

          const Icon =
            meta.icon === "judge"
              ? Scale
              : meta.icon === "sql"
                ? Database
                : meta.icon === "doc"
                  ? FileText
                  : meta.icon === "kg"
                    ? GitFork
                    : meta.icon === "synth"
                      ? Sparkles
                      : meta.icon === "detective"
                        ? Brain
                        : Wrench;

          return (
            <div key={step.step_index}>
              {showIterHeader && (
                <div className="mb-2 mt-1 flex items-center gap-2">
                  <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-slate-300">
                    {step.iteration > 1 && (
                      <RotateCcw size={10} className="text-amber-300" />
                    )}
                    {step.iteration > 1
                      ? `CEGAR Self-Correction · Iteration ${step.iteration}`
                      : `Iteration ${step.iteration}`}
                  </span>
                  <div className="h-px flex-1 bg-slate-800" />
                </div>
              )}

              <div className="flex gap-3 rounded-lg border border-slate-800/80 bg-[#090d16]/75 p-3">
                <div className="flex flex-col items-center">
                  <span className="font-mono text-[10px] text-slate-500">
                    [{String(step.step_index).padStart(2, "0")}]
                  </span>
                </div>

                <div className="min-w-0 flex-1">
                  <div className="mb-1 flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${meta.tone}`}
                    >
                      <Icon size={11} />
                      {meta.label}
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {step.node} · {step.action}
                    </span>
                    {isSkippedDup && (
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[9px] text-amber-300">
                        FINGERPRINT DEDUP
                      </span>
                    )}
                  </div>
                  <p className="break-words text-xs leading-relaxed text-slate-200">
                    {renderInlineCode(step.summary)}
                  </p>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Repair Feedback / CEGAR Counterexample Hints */}
      {repairFeedback.length > 0 && (
        <div className="mt-4 rounded-lg border border-amber-500/25 bg-amber-500/[0.05] p-3">
          <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase text-amber-300">
            <RotateCcw size={11} />
            <span>CEGAR Repair Feedback Log ({repairFeedback.length})</span>
          </div>
          <ul className="space-y-1 font-mono text-[11px] text-slate-300">
            {repairFeedback.map((fb, idx) => (
              <li key={idx} className="break-words leading-snug">
                • {renderInlineCode(fb)}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
