import type {
  AblationBenchmarkResponse,
  InvestigationListResponse,
  InvestigationReport,
  ReadinessResponse,
  SystemDiagnosticsReport,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const errBody = (await response.json()) as {
        message?: string;
        detail?: string;
      };
      detail = errBody.message ?? errBody.detail ?? detail;
    } catch {
      // Keep status text fallback
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function listInvestigations(
  limit = 25,
  offset = 0,
): Promise<InvestigationListResponse> {
  return fetchJson<InvestigationListResponse>(
    `/api/v1/investigations?limit=${limit}&offset=${offset}`,
  );
}

export async function getInvestigation(
  investigationId: string,
): Promise<InvestigationReport> {
  return fetchJson<InvestigationReport>(
    `/api/v1/investigations/${encodeURIComponent(investigationId)}`,
  );
}

export async function createInvestigation(params: {
  question: string;
  max_iterations: number;
  scope?: Record<string, unknown>;
}): Promise<InvestigationReport> {
  return fetchJson<InvestigationReport>("/api/v1/investigations", {
    method: "POST",
    body: JSON.stringify({
      question: params.question,
      max_iterations: params.max_iterations,
      scope: params.scope ?? {},
    }),
  });
}

export async function getReadiness(): Promise<ReadinessResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/health/ready`, {
    cache: "no-store",
  });
  return (await response.json()) as ReadinessResponse;
}

export async function getSystemDiagnostics(): Promise<SystemDiagnosticsReport> {
  return fetchJson<SystemDiagnosticsReport>("/api/v1/system/diagnostics");
}

export async function getAblationBenchmark(): Promise<AblationBenchmarkResponse> {
  return fetchJson<AblationBenchmarkResponse>("/api/v1/benchmarks/ablation");
}
