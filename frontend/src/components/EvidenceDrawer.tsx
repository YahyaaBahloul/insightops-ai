"use client";

import { useEffect } from "react";
import {
  Database,
  FileText,
  Fingerprint,
  GitFork,
  Hash,
  Table2,
  X,
} from "lucide-react";
import type { EvidenceRef } from "@/lib/types";

interface EvidenceDrawerProps {
  evidence: EvidenceRef | null;
  onClose: () => void;
}

export function EvidenceDrawer({ evidence, onClose }: EvidenceDrawerProps) {
  useEffect(() => {
    if (!evidence) return;
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        onClose();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [evidence, onClose]);

  if (!evidence) return null;

  const Icon =
    evidence.source_type === "sql"
      ? Database
      : evidence.source_type === "document"
        ? FileText
        : evidence.source_type === "kg"
          ? GitFork
          : Table2;

  const typeColors: Record<EvidenceRef["source_type"], string> = {
    sql: "border-sky-500/40 bg-sky-500/15 text-sky-300",
    document: "border-violet-500/40 bg-violet-500/15 text-violet-300",
    kg: "border-amber-500/40 bg-amber-500/15 text-amber-300",
    tabular: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="fixed inset-0 bg-black/45 backdrop-blur-[1px]"
        aria-hidden="true"
        onClick={onClose}
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="evidence-drawer-title"
        className="relative z-10 flex h-full w-full max-w-md flex-col border-l border-slate-700/80 bg-[#0d1424] shadow-2xl shadow-black/70"
      >
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3.5">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[11px] font-semibold uppercase ${typeColors[evidence.source_type]}`}
          >
            <Icon size={12} />
            {evidence.source_type}
          </span>
          <h3
            id="evidence-drawer-title"
            className="text-sm font-semibold text-slate-100"
          >
            EvidenceRef Provenance
          </h3>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close evidence inspector"
          className="rounded-md p-1 text-slate-400 transition hover:bg-slate-800 hover:text-white"
        >
          <X size={16} />
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
        <div>
          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Source Identifier
          </div>
          <div className="rounded-md border border-slate-800 bg-[#090d16] px-3 py-2 font-mono text-xs text-sky-300 break-all">
            {evidence.source_id}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2.5">
          <div className="rounded-md border border-slate-800 bg-slate-900/60 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Evidence UUID
            </div>
            <div className="mt-1 truncate font-mono text-[11px] text-slate-300">
              {evidence.id}
            </div>
          </div>

          <div className="rounded-md border border-slate-800 bg-slate-900/60 p-2.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Retrieved At
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-300">
              {new Date(evidence.retrieved_at).toLocaleString()}
            </div>
          </div>
        </div>

        {/* Document Exact Span Provenance */}
        {evidence.source_type === "document" && (
          <div className="rounded-lg border border-violet-500/30 bg-violet-500/8 p-3">
            <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-violet-300">
              Deterministic Character Span
            </div>
            <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
              <div>
                <span className="text-slate-500">page</span>
                <div className="text-slate-100">
                  {evidence.page_number ?? "—"}
                </div>
              </div>
              <div>
                <span className="text-slate-500">char_start</span>
                <div className="text-slate-100">
                  {evidence.char_start ?? "—"}
                </div>
              </div>
              <div>
                <span className="text-slate-500">char_end</span>
                <div className="text-slate-100">{evidence.char_end ?? "—"}</div>
              </div>
            </div>
          </div>
        )}

        {/* SQL Row Digest & Query Hash */}
        {evidence.source_type === "sql" && evidence.row_digest && (
          <div className="rounded-lg border border-sky-500/30 bg-sky-500/8 p-3">
            <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-sky-300">
              <Fingerprint size={12} />
              <span>SQL Row Result Digest (SHA-256)</span>
            </div>
            <div className="break-all font-mono text-[11px] text-slate-200">
              {evidence.row_digest}
            </div>
          </div>
        )}

        {/* Content / Query Hash */}
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
          <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            <Hash size={12} />
            <span>
              {evidence.source_type === "sql"
                ? "Normalized SQL Query Hash (SHA-256)"
                : "Content Hash (SHA-256)"}
            </span>
          </div>
          <div className="break-all font-mono text-[11px] text-slate-300">
            {evidence.content_hash}
          </div>
        </div>

        {/* Verbatim Excerpt */}
        <div>
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Verbatim Retrieved Excerpt / Payload
          </div>
          <pre className="max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-[#090d16] p-3 font-mono text-[11px] leading-relaxed text-slate-200">
            {evidence.excerpt ?? "No text excerpt captured."}
          </pre>
        </div>
      </div>
      </div>
    </div>
  );
}
