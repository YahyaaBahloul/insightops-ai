export type EpistemicStatus =
  | "VERIFIED"
  | "REFUTED"
  | "CONTRADICTED"
  | "INSUFFICIENT_EVIDENCE";

export type EvidenceSourceType = "sql" | "document" | "kg" | "tabular";

export type VerificationLayer =
  | "accounting"
  | "temporal"
  | "datalog"
  | "policy"
  | "smt"
  | "epistemic";

export type VerificationSeverity = "info" | "warning" | "violation";

export interface EvidenceRef {
  id: string;
  source_type: EvidenceSourceType;
  source_id: string;
  content_hash: string;
  row_digest: string | null;
  char_start: number | null;
  char_end: number | null;
  page_number: number | null;
  excerpt: string | null;
  retrieved_at: string;
}

export interface Claim {
  id: string;
  statement: string;
  status: EpistemicStatus;
  confidence: number;
  evidence: EvidenceRef[];
  created_at: string;
}

export interface Hypothesis {
  id: string;
  title: string;
  description: string;
  status: EpistemicStatus;
  supporting_claims: Claim[];
  created_at: string;
}

export interface ContradictionWitness {
  id: string;
  claim_a_id: string;
  claim_b_id: string;
  rule_name: string;
  explanation: string;
  conflicting_evidence: EvidenceRef[];
  detected_at: string;
}

export interface CounterexampleWitness {
  layer: VerificationLayer;
  rule_name: string;
  explanation: string;
  conflicting_ids: string[];
  expected: Record<string, unknown>;
  observed: Record<string, unknown>;
  evidence: EvidenceRef[];
  repair_hint: string;
}

export interface VerificationFinding {
  layer: VerificationLayer;
  rule_name: string;
  passed: boolean;
  severity: VerificationSeverity;
  summary: string;
  details: Record<string, unknown>;
  evidence: EvidenceRef[];
  counterexample: CounterexampleWitness | null;
  repair_hint: string | null;
}

export interface VerificationReport {
  overall_status: EpistemicStatus;
  passed_checks: VerificationFinding[];
  violations: VerificationFinding[];
  warnings: VerificationFinding[];
  contradictions: ContradictionWitness[];
  counterexamples: CounterexampleWitness[];
  repair_hints: string[];
  verified_at: string;
}

export interface AuditTraceStep {
  step_index: number;
  iteration: number;
  node: string;
  actor: string;
  action: string;
  summary: string;
  details: Record<string, unknown>;
  timestamp: string;
}

export interface InvestigationReport {
  investigation_id: string;
  question: string;
  status: "completed" | "failed";
  final_verdict: EpistemicStatus;
  executive_summary: string;
  key_findings: string[];
  iterations_used: number;
  max_iterations: number;
  claims: Claim[];
  hypotheses: Hypothesis[];
  verification_report: VerificationReport | null;
  contradictions: ContradictionWitness[];
  counterexamples: CounterexampleWitness[];
  evidence_refs: EvidenceRef[];
  repair_feedback: string[];
  trace_steps: AuditTraceStep[];
  created_at: string;
  completed_at: string;
}

export interface InvestigationSummaryItem {
  investigation_id: string;
  question: string;
  status: string;
  final_verdict: EpistemicStatus;
  executive_summary: string;
  iterations_used: number;
  max_iterations: number;
  contradiction_count: number;
  counterexample_count: number;
  evidence_count: number;
  created_at: string;
  completed_at: string;
}

export interface InvestigationListResponse {
  items: InvestigationSummaryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface ReadinessCheckItem {
  healthy: boolean;
  detail: string;
  latency_ms?: number;
}

export interface ReadinessResponse {
  status: "ready" | "not_ready";
  checks: Record<string, ReadinessCheckItem>;
}

export interface SystemDiagnosticsReport {
  snapshot: {
    machine_arch: string;
    system_name: string;
    platform_release: string;
    python_version: string;
    cpu_count_logical: number;
    total_memory_mib: number;
    available_memory_mib: number;
    memory_used_percent: number;
    swap_total_mib: number;
    swap_used_mib: number;
    swap_used_percent: number;
    process_rss_mib: number;
  };
  is_native_arm64: boolean;
  pressure_status: "healthy" | "elevated_swap" | "low_memory" | "critical";
  warnings: string[];
  collected_at: string;
}

export interface WilsonInterval {
  k: number;
  n: number;
  rate: number;
  ci_low: number;
  ci_high: number;
}

export interface ArmSummaryMetrics {
  arm: "llm_only" | "rag_sql_no_judge" | "neuro_symbolic_full";
  model_name: string;
  run_count: number;
  error_count: number;
  verdict_accuracy: WilsonInterval;
  macro_f1: number;
  per_class_f1: Record<string, number>;
  anomaly_recall: WilsonInterval;
  false_positive_rate: WilsonInterval;
  silent_hallucination_rate: WilsonInterval;
  false_verified_rate: WilsonInterval;
  numeric_misattribution_rate: WilsonInterval;
  citation_grounding_rate: WilsonInterval;
  abstention_accuracy: WilsonInterval;
  median_latency_ms: number;
  p95_latency_ms: number;
  avg_tokens_per_sec: number;
  peak_rss_mb: number;
  avg_swap_delta_mb: number;
  max_swap_delta_mb: number;
}

export interface ScenarioArmCell {
  predicted_verdict: EpistemicStatus;
  verdict_correct: boolean;
  detected_anomalies: string[];
  spurious_anomalies: string[];
  latency_ms: number;
  tokens_per_sec: number;
  iterations_used: number;
  grounded_claims: number;
  total_claims: number;
  swap_delta_mb: number;
  error: string | null;
}

export interface BenchmarkScenarioRow {
  scenario_id: string;
  title: string;
  category: string;
  domain: string;
  expected_verdict: EpistemicStatus;
  expected_anomalies: string[];
  arms: Record<string, ScenarioArmCell>;
}

export interface AblationBenchmarkResponse {
  generated_at: string;
  model_name: string;
  hardware: string;
  scenario_count: number;
  total_runs: number;
  cooldown_seconds: number;
  max_iterations: number;
  arms: ArmSummaryMetrics[];
  scenarios: BenchmarkScenarioRow[];
  mlflow_run_ids: Record<string, string>;
}
