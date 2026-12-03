import type {
  AuditResponse,
  BenchmarksResponse,
  BondListResponse,
  BondTraceResponse,
  ExplainResponse,
  HealthResponse,
  ScreeningResponse,
  TamperVerifyResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  bonds: (params: {
    split?: string;
    bank?: string;
    search?: string;
    missing_only?: boolean;
    limit?: number;
    offset?: number;
  }) => {
    const q = new URLSearchParams();
    if (params.split) q.set("split", params.split);
    if (params.bank) q.set("bank", params.bank);
    if (params.search) q.set("search", params.search);
    if (params.missing_only) q.set("missing_only", "true");
    if (params.limit !== undefined) q.set("limit", String(params.limit));
    if (params.offset !== undefined) q.set("offset", String(params.offset));
    return requestJson<BondListResponse>(`/api/bonds?${q.toString()}`);
  },
  trace: (bondId: string, modelKey: string) =>
    requestJson<BondTraceResponse>(`/api/trace/${encodeURIComponent(bondId)}?model_key=${encodeURIComponent(modelKey)}`),
  explain: (payload: {
    model_key: string;
    rating_tier: number;
    years_to_maturity: number;
    coupon_pct: number;
    carbon_score: number;
    controversies: number;
  }) =>
    requestJson<ExplainResponse>("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  benchmarks: () => requestJson<BenchmarksResponse>("/api/benchmarks"),
  screening: () => requestJson<ScreeningResponse>("/api/screening"),
  audit: () => requestJson<AuditResponse>("/api/audit"),
  verifyTamper: (commitment: string, record: unknown) =>
    requestJson<TamperVerifyResponse>("/api/audit/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ commitment, record }),
    }),
  saveEvidence: (bondId: string, modelKey: string) =>
    requestJson<{ saved_path: string }>(
      `/api/evidence/save?bond_id=${encodeURIComponent(bondId)}&model_key=${encodeURIComponent(modelKey)}`,
      { method: "POST" }
    ),
};

