"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertCircle, Loader2, Scale } from "lucide-react";
import {
  createInvestigation,
  getAblationBenchmark,
  getInvestigation,
  getReadiness,
  getSystemDiagnostics,
  listInvestigations,
} from "@/lib/api";
import type {
  AblationBenchmarkResponse,
  EvidenceRef,
  InvestigationReport,
  InvestigationSummaryItem,
  ReadinessResponse,
  SystemDiagnosticsReport,
} from "@/lib/types";
import { BenchmarkView } from "./BenchmarkView";
import { EvidenceDrawer } from "./EvidenceDrawer";
import { PRESET_PROMPTS, Sidebar } from "./Sidebar";
import { SymbolicJudgePanel } from "./SymbolicJudgePanel";
import { SystemHealthBar, type WorkspaceTab } from "./SystemHealthBar";
import { TraceTimeline } from "./TraceTimeline";
import { VerdictHeader } from "./VerdictHeader";

export function WorkspaceApp() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("workspace");

  // System health & telemetry
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [diagnostics, setDiagnostics] =
    useState<SystemDiagnosticsReport | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  // Investigations list + active report
  const [history, setHistory] = useState<InvestigationSummaryItem[]>([]);
  const [totalHistory, setTotalHistory] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeReport, setActiveReport] = useState<InvestigationReport | null>(
    null,
  );
  const [loadingReport, setLoadingReport] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);

  // Launcher state (lifted so tab switches preserve draft prompt)
  const [questionDraft, setQuestionDraft] = useState(
    PRESET_PROMPTS[0]?.question ?? "",
  );
  const [maxIterationsDraft, setMaxIterationsDraft] = useState(3);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);

  const handleSelectTab = useCallback((tab: WorkspaceTab) => {
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: "instant" });
  }, []);

  // Evidence drawer
  const [inspectedEvidence, setInspectedEvidence] =
    useState<EvidenceRef | null>(null);

  // M6 Benchmark tab
  const [benchmark, setBenchmark] = useState<AblationBenchmarkResponse | null>(
    null,
  );
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);

  const loadInvestigationById = useCallback(async (id: string) => {
    setSelectedId(id);
    setLoadingReport(true);
    setReportError(null);
    setInspectedEvidence(null);
    try {
      const report = await getInvestigation(id);
      setActiveReport(report);
    } catch (err) {
      setReportError(
        err instanceof Error ? err.message : "Failed to load investigation.",
      );
    } finally {
      setLoadingReport(false);
    }
  }, []);

  const refreshWorkspace = useCallback(async () => {
    setRefreshing(true);
    try {
      const [readyRes, diagRes, histRes] = await Promise.allSettled([
        getReadiness(),
        getSystemDiagnostics(),
        listInvestigations(25, 0),
      ]);

      if (readyRes.status === "fulfilled") {
        setReadiness(readyRes.value);
      }
      if (diagRes.status === "fulfilled") {
        setDiagnostics(diagRes.value);
      }
      if (histRes.status === "fulfilled") {
        setHistory(histRes.value.items);
        setTotalHistory(histRes.value.total);
        // Auto-select the latest persisted audit on initial load for instant walkthroughs
        const first = histRes.value.items[0];
        if (first && !selectedId) {
          void loadInvestigationById(first.investigation_id);
        }
      }
    } finally {
      setRefreshing(false);
    }
  }, [loadInvestigationById, selectedId]);

  const loadBenchmark = useCallback(async () => {
    setBenchmarkLoading(true);
    setBenchmarkError(null);
    try {
      const data = await getAblationBenchmark();
      setBenchmark(data);
    } catch (err) {
      setBenchmarkError(
        err instanceof Error ? err.message : "Failed to load M6 benchmark.",
      );
    } finally {
      setBenchmarkLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshWorkspace();
    void loadBenchmark();
    // Initial hydration only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleLaunchInvestigation(
    question: string,
    maxIterations: number,
  ): Promise<void> {
    setLaunching(true);
    setLaunchError(null);
    setActiveTab("workspace");
    try {
      const report = await createInvestigation({
        question,
        max_iterations: maxIterations,
      });
      setActiveReport(report);
      setSelectedId(report.investigation_id);
      setInspectedEvidence(null);
      // Reload history & system telemetry after run completes
      const histRes = await listInvestigations(25, 0);
      setHistory(histRes.items);
      setTotalHistory(histRes.total);
      const diagRes = await getSystemDiagnostics();
      setDiagnostics(diagRes);
    } catch (err) {
      setLaunchError(
        err instanceof Error
          ? err.message
          : "Investigation request failed. Verify FastAPI & Ollama are running.",
      );
    } finally {
      setLaunching(false);
    }
  }

  return (
    <div className="flex min-h-screen flex-col bg-[#090d16]">
      <SystemHealthBar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        readiness={readiness}
        diagnostics={diagnostics}
        loading={refreshing}
        onRefresh={() => {
          void refreshWorkspace();
          if (activeTab === "benchmark") {
            void loadBenchmark();
          }
        }}
      />

      {activeTab === "benchmark" ? (
        <main className="flex-1">
          <BenchmarkView
            benchmark={benchmark}
            error={benchmarkError}
            loading={benchmarkLoading}
          />
        </main>
      ) : (
        <div className="mx-auto grid w-full max-w-[1680px] flex-1 grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)]">
          <div className="lg:sticky lg:top-[57px] lg:h-[calc(100vh-57px)]">
            <Sidebar
              history={history}
              totalHistory={totalHistory}
              selectedId={selectedId}
              question={questionDraft}
              onQuestionChange={setQuestionDraft}
              maxIterations={maxIterationsDraft}
              onMaxIterationsChange={setMaxIterationsDraft}
              onSelectInvestigation={(id) => {
                void loadInvestigationById(id);
              }}
              onLaunchInvestigation={handleLaunchInvestigation}
              launching={launching}
              launchError={launchError}
            />
          </div>

          <main className="min-w-0 p-5">
            {loadingReport ? (
              <div className="flex h-64 items-center justify-center gap-2 text-sm text-slate-400">
                <Loader2 size={18} className="animate-spin text-sky-400" />
                <span>Loading persisted investigation audit trail...</span>
              </div>
            ) : reportError ? (
              <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-200">
                <AlertCircle size={16} className="mt-0.5 shrink-0" />
                <span>{reportError}</span>
              </div>
            ) : activeReport ? (
              <div className="space-y-5">
                <VerdictHeader
                  report={activeReport}
                  onSelectEvidence={setInspectedEvidence}
                />
                <div className="grid gap-5 xl:grid-cols-2">
                  <SymbolicJudgePanel
                    report={activeReport}
                    onSelectEvidence={setInspectedEvidence}
                  />
                  <TraceTimeline
                    steps={activeReport.trace_steps}
                    repairFeedback={activeReport.repair_feedback}
                  />
                </div>
              </div>
            ) : (
              <div className="flex h-[60vh] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#0f1624]/50 p-8 text-center">
                <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/10 text-sky-300">
                  <Scale size={22} />
                </div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Select a Persisted Audit or Launch a New Investigation
                </h2>
                <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                  Every verdict is adjudicated deterministically by{" "}
                  <strong className="text-slate-200">Le Juge</strong> (Z3 SMT
                  minimal UNSAT cores, Simpson&apos;s Paradox mix-shift
                  decomposition, Datalog conflict chains, and SHA-256{" "}
                  <code>EvidenceRef</code> provenance).
                </p>
              </div>
            )}
          </main>
        </div>
      )}

      <EvidenceDrawer
        evidence={inspectedEvidence}
        onClose={() => setInspectedEvidence(null)}
      />
    </div>
  );
}
