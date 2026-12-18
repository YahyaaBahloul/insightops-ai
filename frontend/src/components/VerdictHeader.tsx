"use client";

import {
  CheckCircle2,
  Database,
  FileText,
  GitFork,
  Layers,
  ShieldAlert,
  Table2,
} from "lucide-react";
import type { EvidenceRef, InvestigationReport } from "@/lib/types";
import { VerdictBadge } from "./VerdictBadge";

interface VerdictHeaderProps {
  report: InvestigationReport;
  onSelectEvidence: (ref: EvidenceRef) => void;
}

export function EvidenceChip({
  evidence,
  onClick,
}: {
  evidence: EvidenceRef;
  onClick: () => void;
}) {
  const Icon =
    evidence.source_type === "sql"
      ? Database
      : evidence.source_type === "document"
        ? FileText
        : evidence.source_type === "kg"
          ? GitFork
          : Table2;

  const badgeTone =
    evidence.source_type === "sql"
      ? "border-sky-500/35 bg-sky-500/10 text-sky-200 hover:bg-sky-500/20"
      : evidence.source_type === "document"
        ? "border-violet-500/35 bg-violet-500/10 text-violet-200 hover:bg-violet-500/20"
        : evidence.source_type === "kg"
          ? "border-amber-500/35 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20"
          : "border-emerald-500/35 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/20";

  const locator =
    evidence.source_type === "document" && evidence.page_number !== null
      ? `p.${evidence.page_number} [${evidence.char_start ?? 0}:${evidence.char_end ?? 0}]`
      : evidence.source_type === "sql" && evidence.row_digest
        ? `#${evidence.row_digest.slice(0, 8)}`
        : "";

  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex max-w-full min-w-0 items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[10px] transition ${badgeTone}`}
      title={`Inspect provenance for ${evidence.source_id}${locator ? ` ${locator}` : ""}`}
    >
      <Icon size={10} className="shrink-0" />
      <span className="min-w-0 max-w-[165px] truncate">
        {evidence.source_id}
      </span>
      {locator && (
        <span className="shrink-0 text-[9.5px] opacity-85">{locator}</span>
      )}
    </button>
  );
}

export function VerdictHeader({
  report,
  onSelectEvidence,
}: VerdictHeaderProps) {
  const passedCount = report.verification_report?.passed_checks.length ?? 0;
  const violationCount = report.verification_report?.violations.length ?? 0;

  return (
    <section className="rounded-xl border border-slate-800/90 bg-[#0f1624] p-5 shadow-lg shadow-black/20">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0 flex-1">
          <div className="mb-2 flex flex-wrap items-center gap-2.5">
            <VerdictBadge verdict={report.final_verdict} size="lg" />
            <span className="rounded-md border border-slate-700/80 bg-slate-900/90 px-2.5 py-1 font-mono text-[11px] text-slate-300">
              Iterations: {report.iterations_used}/{report.max_iterations}
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              ID: {report.investigation_id.slice(0, 8)}
            </span>
          </div>
          <h1 className="text-base font-semibold leading-snug text-slate-100">
            {report.question}
          </h1>
        </div>

        {/* Quantitative Proof Counters */}
        <div className="grid grid-cols-4 gap-2 text-center font-mono">
          <div className="rounded-lg border border-slate-800 bg-[#090d16] px-3 py-2">
            <div className="text-sm font-bold text-emerald-300">
              {passedCount}
            </div>
            <div className="text-[9px] uppercase text-slate-500">Passed</div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] px-3 py-2">
            <div
              className={`text-sm font-bold ${violationCount > 0 ? "text-amber-300" : "text-slate-400"}`}
            >
              {violationCount}
            </div>
            <div className="text-[9px] uppercase text-slate-500">
              Violations
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] px-3 py-2">
            <div
              className={`text-sm font-bold ${report.contradictions.length > 0 ? "text-rose-300" : "text-slate-400"}`}
            >
              {report.contradictions.length}
            </div>
            <div className="text-[9px] uppercase text-slate-500">
              Contradict.
            </div>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] px-3 py-2">
            <div className="text-sm font-bold text-sky-300">
              {report.evidence_refs.length}
            </div>
            <div className="text-[9px] uppercase text-slate-500">
              EvidenceRefs
            </div>
          </div>
        </div>
      </div>

      {/* Executive Summary */}
      <div className="mt-4 rounded-lg border border-slate-800/80 bg-[#090d16]/80 p-3.5">
        <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          Executive Audit Summary
        </div>
        <p className="text-xs leading-relaxed text-slate-200">
          {report.executive_summary}
        </p>
      </div>

      {/* Grounded Claims with Clickable Evidence Chips */}
      {report.claims.length > 0 && (
        <div className="mt-4">
          <div className="mb-2 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            <Layers size={12} className="text-sky-400" />
            <span>Adjudicated Claims ({report.claims.length})</span>
          </div>
          <div className="space-y-2">
            {report.claims.map((claim) => (
              <div
                key={claim.id}
                className="rounded-lg border border-slate-800/80 bg-slate-900/45 p-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-xs leading-relaxed text-slate-200">
                    {claim.statement}
                  </p>
                  <span className="shrink-0">
                    {claim.evidence.length > 0 ? (
                      <CheckCircle2
                        size={14}
                        className="text-emerald-400"
                        aria-label="Grounded claim"
                      />
                    ) : (
                      <ShieldAlert
                        size={14}
                        className="text-amber-400"
                        aria-label="Ungrounded claim"
                      />
                    )}
                  </span>
                </div>
                {claim.evidence.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {claim.evidence.map((ref) => (
                      <EvidenceChip
                        key={`${claim.id}-${ref.id}`}
                        evidence={ref}
                        onClick={() => onSelectEvidence(ref)}
                      />
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Deduplicated Evidence Strip */}
      {report.evidence_refs.length > 0 && (
        <div className="mt-4 border-t border-slate-800/80 pt-3">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Grounded EvidenceRefs — Click any citation to inspect cryptographic
            provenance
          </div>
          <div className="flex flex-wrap gap-1.5">
            {report.evidence_refs.map((ref) => (
              <EvidenceChip
                key={ref.id}
                evidence={ref}
                onClick={() => onSelectEvidence(ref)}
              />
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
