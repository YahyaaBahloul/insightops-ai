"use client";

import {
  AlertOctagon,
  CheckCircle2,
  Clock,
  Cpu,
  GitBranch,
  Scale,
  ShieldAlert,
  TrendingDown,
} from "lucide-react";
import type {
  ContradictionWitness,
  CounterexampleWitness,
  EvidenceRef,
  InvestigationReport,
} from "@/lib/types";
import { EvidenceChip } from "./VerdictHeader";

interface SymbolicJudgePanelProps {
  report: InvestigationReport;
  onSelectEvidence: (ref: EvidenceRef) => void;
}

function asNumber(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function asStringArray(val: unknown): string[] {
  return Array.isArray(val) ? val.map((item) => String(item)) : [];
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

function truncateLabel(value: string, maxLen: number): string {
  return value.length > maxLen ? `${value.slice(0, maxLen - 1)}…` : value;
}

function mergeUniqueEvidence(lists: EvidenceRef[][]): EvidenceRef[] {
  const seen = new Set<string>();
  const merged: EvidenceRef[] = [];
  for (const list of lists) {
    for (const ref of list) {
      const key = `${ref.source_type}|${ref.source_id}|${ref.content_hash}|${ref.row_digest ?? ""}|${ref.page_number ?? ""}|${ref.char_start ?? ""}|${ref.char_end ?? ""}`;
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(ref);
      }
    }
  }
  return merged;
}

function SimpsonsParadoxCard({
  witness,
  onSelectEvidence,
}: {
  witness: CounterexampleWitness;
  onSelectEvidence: (ref: EvidenceRef) => void;
}) {
  const p1 = asNumber(witness.observed.p1_aggregate_rate);
  const p2 = asNumber(witness.observed.p2_aggregate_rate);
  const aggDelta = asNumber(witness.observed.aggregate_delta) ?? 0;
  const rateEffect = asNumber(witness.observed.rate_effect) ?? 0;
  const mixEffect = asNumber(witness.observed.mix_effect) ?? 0;
  const interaction = asNumber(witness.observed.interaction_effect) ?? 0;
  const maxMag = Math.max(
    Math.abs(aggDelta),
    Math.abs(rateEffect),
    Math.abs(mixEffect),
    0.01,
  );

  const bars = [
    {
      label: "Rate Effect (Within-Segment)",
      value: rateEffect,
      tone: rateEffect >= 0 ? "bg-emerald-400" : "bg-rose-400",
      textTone: rateEffect >= 0 ? "text-emerald-300" : "text-rose-300",
    },
    {
      label: "Mix-Shift Effect (Volume Weight)",
      value: mixEffect,
      tone: mixEffect >= 0 ? "bg-sky-400" : "bg-amber-400",
      textTone: mixEffect >= 0 ? "text-sky-300" : "text-amber-300",
    },
    {
      label: "Observed Aggregate Delta",
      value: aggDelta,
      tone: aggDelta >= 0 ? "bg-emerald-300" : "bg-rose-400",
      textTone: aggDelta >= 0 ? "text-emerald-200" : "text-rose-300",
    },
  ];

  return (
    <div className="rounded-xl border border-amber-500/35 bg-amber-500/[0.06] p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <TrendingDown size={15} className="text-amber-300" />
          <span className="text-xs font-semibold text-amber-200">
            Simpson&apos;s Paradox &amp; Mix-Shift Decomposition
          </span>
        </div>
        <span className="rounded bg-amber-500/20 px-2 py-0.5 font-mono text-[10px] text-amber-200">
          {String(witness.observed.direction ?? "paradox_detected")}
        </span>
      </div>

      <p className="text-xs leading-relaxed text-slate-200">
        {witness.explanation}
      </p>

      {p1 !== null && p2 !== null && (
        <div className="mt-3 grid grid-cols-3 gap-2 rounded-lg border border-slate-800 bg-[#090d16] p-2.5 text-center font-mono text-xs">
          <div>
            <div className="text-[10px] text-slate-500">Period 1 Agg.</div>
            <div className="font-semibold text-slate-100">
              {(p1 * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">Period 2 Agg.</div>
            <div className="font-semibold text-amber-300">
              {(p2 * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-500">Interaction</div>
            <div className="font-semibold text-slate-300">
              {(interaction * 100).toFixed(2)}pp
            </div>
          </div>
        </div>
      )}

      {/* Visual Decomposition Bars */}
      <div className="mt-3 space-y-2.5">
        {bars.map((bar) => {
          const pctWidth = Math.min(100, (Math.abs(bar.value) / maxMag) * 100);
          return (
            <div key={bar.label}>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-slate-300">{bar.label}</span>
                <span className={`font-mono font-semibold ${bar.textTone}`}>
                  {bar.value >= 0 ? "+" : ""}
                  {(bar.value * 100).toFixed(2)} pp
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800/90">
                <div
                  className={`h-full rounded-full ${bar.tone}`}
                  style={{ width: `${Math.max(4, pctWidth)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {witness.conflicting_ids.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-[10px] text-slate-400">
            Segments:
          </span>
          {witness.conflicting_ids.map((seg) => (
            <span
              key={seg}
              className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-200"
            >
              {seg}
            </span>
          ))}
        </div>
      )}

      {witness.evidence.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5 border-t border-amber-500/20 pt-2.5">
          {witness.evidence.map((ref) => (
            <EvidenceChip
              key={`sp-${ref.id}`}
              evidence={ref}
              onClick={() => onSelectEvidence(ref)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function Z3UnsatCard({
  witness,
  onSelectEvidence,
}: {
  witness: CounterexampleWitness;
  onSelectEvidence: (ref: EvidenceRef) => void;
}) {
  const coreMap =
    typeof witness.observed.minimal_unsat_core === "object" &&
    witness.observed.minimal_unsat_core !== null
      ? (witness.observed.minimal_unsat_core as Record<string, string>)
      : {};

  return (
    <div className="rounded-xl border border-rose-500/40 bg-rose-500/[0.06] p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu size={15} className="text-rose-300" />
          <span className="text-xs font-semibold text-rose-200">
            Z3 SMT Formal Proof — Minimal UNSAT Core
          </span>
        </div>
        <span className="rounded border border-rose-500/40 bg-rose-500/20 px-2 py-0.5 font-mono text-[10px] font-bold text-rose-200">
          UNSAT ({witness.conflicting_ids.length} constraints)
        </span>
      </div>

      <div className="mt-2 space-y-1.5 rounded-lg border border-rose-500/25 bg-[#090d16] p-3 font-mono text-[11px]">
        {witness.conflicting_ids.map((cid) => (
          <div key={cid} className="flex flex-col gap-0.5">
            <span className="text-rose-300">[{cid}]</span>
            {coreMap[cid] && (
              <span className="pl-3 text-slate-300">{coreMap[cid]}</span>
            )}
          </div>
        ))}
      </div>

      {witness.repair_hint && (
        <p className="mt-2.5 text-[11px] text-slate-400">
          <span className="font-semibold text-slate-300">Repair Hint:</span>{" "}
          {witness.repair_hint}
        </p>
      )}

      {witness.evidence.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5 border-t border-rose-500/20 pt-2.5">
          {witness.evidence.map((ref) => (
            <EvidenceChip
              key={`z3-${ref.id}`}
              evidence={ref}
              onClick={() => onSelectEvidence(ref)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function DatalogChainGraphCard({
  witness,
  onSelectEvidence,
}: {
  witness: CounterexampleWitness;
  onSelectEvidence: (ref: EvidenceRef) => void;
}) {
  const terms = asStringArray(witness.observed.terms);
  const predicate = String(witness.observed.predicate ?? "DERIVED_VIOLATION");
  const ruleName = String(witness.observed.rule_name ?? witness.rule_name);
  const sourceNode = terms[0] ?? "Source Actor";
  const targetNode = terms[1] ?? "Target Entity";
  const isConflict = predicate === "CONFLICT_OF_INTEREST";
  const intermediateLabel = isConflict
    ? "Shared Holding / Org"
    : "Transitive Supply Chain";

  return (
    <div className="rounded-xl border border-violet-500/35 bg-violet-500/[0.06] p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <GitBranch size={15} className="text-violet-300" />
          <span className="text-xs font-semibold text-violet-200">
            Datalog / Knowledge Graph Derivation
          </span>
        </div>
        <span className="rounded bg-violet-500/20 px-2 py-0.5 font-mono text-[10px] text-violet-200">
          {predicate}
        </span>
      </div>

      <p className="text-xs leading-relaxed text-slate-200">
        {renderInlineCode(witness.explanation)}
      </p>

      {/* Inline SVG Node-Link Chain Diagram */}
      <div className="mt-3 overflow-hidden rounded-lg border border-slate-800 bg-[#090d16] p-2.5">
        <svg
          viewBox="0 0 640 132"
          preserveAspectRatio="xMidYMid meet"
          className="block h-auto w-full"
          role="img"
          aria-label={`Datalog derivation graph: ${sourceNode} to ${targetNode}`}
        >
          <defs>
            <marker
              id="arrow-violet"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#a78bfa" />
            </marker>
            <marker
              id="arrow-rose"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#fb7185" />
            </marker>
          </defs>

          {/* Top path: Source -> Intermediate -> Target */}
          <line
            x1="192"
            y1="42"
            x2="246"
            y2="42"
            stroke="#a78bfa"
            strokeWidth="1.8"
            markerEnd="url(#arrow-violet)"
          />
          <line
            x1="394"
            y1="42"
            x2="448"
            y2="42"
            stroke="#a78bfa"
            strokeWidth="1.8"
            markerEnd="url(#arrow-violet)"
          />

          {/* Derived violation arc along bottom */}
          <path
            d="M 100 66 Q 320 122 540 66"
            fill="none"
            stroke="#fb7185"
            strokeWidth="2"
            strokeDasharray="5 4"
            markerEnd="url(#arrow-rose)"
          />
          <text
            x="320"
            y="114"
            textAnchor="middle"
            fill="#fda4af"
            fontSize="10"
            fontFamily="monospace"
            fontWeight="600"
          >
            {predicate} (rule: {ruleName})
          </text>

          {/* Source Node */}
          <g>
            <title>{sourceNode}</title>
            <rect
              x="12"
              y="20"
              width="176"
              height="44"
              rx="8"
              fill="#151f32"
              stroke="#38bdf8"
              strokeWidth="1.5"
            />
            <text
              x="100"
              y="38"
              textAnchor="middle"
              fill="#7dd3fc"
              fontSize="9"
              fontFamily="monospace"
            >
              SOURCE ENTITY
            </text>
            <text
              x="100"
              y="53"
              textAnchor="middle"
              fill="#f1f5f9"
              fontSize="11"
              fontWeight="600"
            >
              {truncateLabel(sourceNode, 22)}
            </text>
          </g>

          {/* Intermediate Hop Node */}
          <rect
            x="250"
            y="20"
            width="140"
            height="44"
            rx="8"
            fill="#151f32"
            stroke="#a78bfa"
            strokeWidth="1.5"
          />
          <text
            x="320"
            y="38"
            textAnchor="middle"
            fill="#c4b5fd"
            fontSize="9"
            fontFamily="monospace"
          >
            KG BRIDGE
          </text>
          <text
            x="320"
            y="53"
            textAnchor="middle"
            fill="#e2e8f0"
            fontSize="10.5"
          >
            {intermediateLabel}
          </text>

          {/* Target Node */}
          <g>
            <title>{targetNode}</title>
            <rect
              x="452"
              y="20"
              width="176"
              height="44"
              rx="8"
              fill="#151f32"
              stroke="#fb7185"
              strokeWidth="1.5"
            />
            <text
              x="540"
              y="38"
              textAnchor="middle"
              fill="#fda4af"
              fontSize="9"
              fontFamily="monospace"
            >
              IMPACTED TARGET
            </text>
            <text
              x="540"
              y="53"
              textAnchor="middle"
              fill="#f1f5f9"
              fontSize="11"
              fontWeight="600"
            >
              {truncateLabel(targetNode, 22)}
            </text>
          </g>
        </svg>
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-slate-400">
        <span>Base Fact IDs ({witness.conflicting_ids.length}):</span>
        {witness.conflicting_ids.slice(0, 6).map((fid) => (
          <span
            key={fid}
            className="rounded border border-slate-800 bg-slate-900 px-1.5 py-0.5 text-slate-300"
          >
            {fid.length > 26 ? `${fid.slice(0, 26)}…` : fid}
          </span>
        ))}
      </div>

      {witness.evidence.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5 border-t border-violet-500/20 pt-2.5">
          {witness.evidence.map((ref) => (
            <EvidenceChip
              key={`kg-${ref.id}`}
              evidence={ref}
              onClick={() => onSelectEvidence(ref)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function ContradictionCard({
  witness,
  onSelectEvidence,
}: {
  witness: ContradictionWitness;
  onSelectEvidence: (ref: EvidenceRef) => void;
}) {
  const sourceA = witness.conflicting_evidence[0];
  const sourceB = witness.conflicting_evidence[1];

  return (
    <div className="rounded-xl border border-rose-500/40 bg-rose-500/[0.08] p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <AlertOctagon size={15} className="text-rose-300" />
          <span className="text-xs font-semibold text-rose-200">
            Cross-Source Contradiction Witness
          </span>
        </div>
        <span className="rounded bg-rose-500/20 px-2 py-0.5 font-mono text-[10px] text-rose-200">
          {witness.rule_name}
        </span>
      </div>

      <p className="text-xs leading-relaxed text-slate-100">
        {renderInlineCode(witness.explanation)}
      </p>

      {sourceA && sourceB && (
        <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-2">
          <div className="min-w-0 overflow-hidden rounded-lg border border-slate-800 bg-[#090d16] p-2.5">
            <div className="mb-1.5 flex flex-col items-start gap-1.5">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wide text-sky-300">
                Source A ({sourceA.source_type})
              </span>
              <EvidenceChip
                evidence={sourceA}
                onClick={() => onSelectEvidence(sourceA)}
              />
            </div>
            <p className="line-clamp-3 break-words font-mono text-[11px] text-slate-300">
              {sourceA.excerpt ?? sourceA.source_id}
            </p>
          </div>
          <div className="min-w-0 overflow-hidden rounded-lg border border-slate-800 bg-[#090d16] p-2.5">
            <div className="mb-1.5 flex flex-col items-start gap-1.5">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wide text-violet-300">
                Source B ({sourceB.source_type})
              </span>
              <EvidenceChip
                evidence={sourceB}
                onClick={() => onSelectEvidence(sourceB)}
              />
            </div>
            <p className="line-clamp-3 break-words font-mono text-[11px] text-slate-300">
              {sourceB.excerpt ?? sourceB.source_id}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

export function SymbolicJudgePanel({
  report,
  onSelectEvidence,
}: SymbolicJudgePanelProps) {
  const simpsonsWitnesses = report.counterexamples.filter(
    (ce) => ce.rule_name === "accounting_simpsons_paradox_mix_shift",
  );
  const z3Witnesses = report.counterexamples.filter((ce) => ce.layer === "smt");
  const datalogWitnesses = report.counterexamples.filter(
    (ce) => ce.layer === "datalog",
  );
  const rawOtherWitnesses = report.counterexamples.filter(
    (ce) =>
      ce.rule_name !== "accounting_simpsons_paradox_mix_shift" &&
      ce.layer !== "smt" &&
      ce.layer !== "datalog" &&
      !ce.rule_name.startsWith("epistemic_cross_source_"),
  );
  // Deduplicate identical policy/temporal cards while preserving all unique EvidenceRefs
  const otherWitnessMap = new Map<string, CounterexampleWitness>();
  for (const witness of rawOtherWitnesses) {
    const key = `${witness.layer}|${witness.rule_name}|${witness.explanation}`;
    const existing = otherWitnessMap.get(key);
    if (!existing) {
      otherWitnessMap.set(key, witness);
    } else {
      otherWitnessMap.set(key, {
        ...existing,
        evidence: mergeUniqueEvidence([existing.evidence, witness.evidence]),
      });
    }
  }
  const otherWitnesses = Array.from(otherWitnessMap.values());
  const passedChecks = report.verification_report?.passed_checks ?? [];

  return (
    <section className="min-w-0 rounded-xl border border-slate-800/90 bg-[#0f1624] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
        <div className="flex items-center gap-2">
          <Scale size={16} className="text-sky-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Symbolic Judge Proof Panel (&ldquo;Le Juge&rdquo;)
          </h2>
        </div>
        <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
          0 LLM CALLS · 100% DETERMINISTIC
        </span>
      </div>

      <div className="space-y-4">
        {/* 1. Cross-Source Contradictions */}
        {report.contradictions.map((w) => (
          <ContradictionCard
            key={w.id}
            witness={w}
            onSelectEvidence={onSelectEvidence}
          />
        ))}

        {/* 2. Z3 Minimal UNSAT Cores */}
        {z3Witnesses.map((w, idx) => (
          <Z3UnsatCard
            key={`z3-${idx}-${w.rule_name}`}
            witness={w}
            onSelectEvidence={onSelectEvidence}
          />
        ))}

        {/* 3. Simpson's Paradox Mix-Shift Decomposition */}
        {simpsonsWitnesses.map((w, idx) => (
          <SimpsonsParadoxCard
            key={`sp-${idx}`}
            witness={w}
            onSelectEvidence={onSelectEvidence}
          />
        ))}

        {/* 4. Datalog / KG Conflict & Supply-Chain Chains */}
        {datalogWitnesses.map((w, idx) => (
          <DatalogChainGraphCard
            key={`dl-${idx}-${w.rule_name}`}
            witness={w}
            onSelectEvidence={onSelectEvidence}
          />
        ))}

        {/* 5. Policy, Temporal & Other Symbolic Violations */}
        {otherWitnesses.map((w, idx) => {
          const Icon = w.layer === "temporal" ? Clock : ShieldAlert;
          return (
            <div
              key={`other-${idx}-${w.rule_name}`}
              className="rounded-xl border border-amber-500/30 bg-slate-900/60 p-3.5"
            >
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-200">
                  <Icon size={14} />
                  <span>
                    [{w.layer.toUpperCase()}] {w.rule_name}
                  </span>
                </span>
              </div>
              <p className="text-xs leading-relaxed text-slate-200">
                {renderInlineCode(w.explanation)}
              </p>
              {w.evidence.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {w.evidence.map((ref) => (
                    <EvidenceChip
                      key={`oth-${idx}-${ref.id}`}
                      evidence={ref}
                      onClick={() => onSelectEvidence(ref)}
                    />
                  ))}
                </div>
              )}
            </div>
          );
        })}

        {/* Clean Compliant Case Banner */}
        {report.contradictions.length === 0 &&
          report.counterexamples.length === 0 && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-4 text-xs text-emerald-200">
              No symbolic violations, Z3 UNSAT cores, or cross-source
              contradictions detected.
            </div>
          )}

        {/* Passed Deterministic Checks */}
        {passedChecks.length > 0 && (
          <details className="rounded-lg border border-slate-800 bg-[#090d16]/70 p-3">
            <summary className="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-300">
              <CheckCircle2 size={14} className="text-emerald-400" />
              <span>Passed Deterministic Checks ({passedChecks.length})</span>
            </summary>
            <ul className="mt-2.5 space-y-1.5 border-t border-slate-800/80 pt-2.5">
              {passedChecks.map((chk, idx) => (
                <li
                  key={`${chk.rule_name}-${idx}`}
                  className="flex items-start gap-2 text-[11px] text-slate-300"
                >
                  <span className="mt-0.5 shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[9px] uppercase text-emerald-300">
                    {chk.layer}
                  </span>
                  <span>{renderInlineCode(chk.summary)}</span>
                </li>
              ))}
            </ul>
          </details>
        )}
      </div>
    </section>
  );
}
