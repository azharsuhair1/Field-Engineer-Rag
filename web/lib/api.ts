import type { ApiErrorBody, Example, HealthResponse, QueryRequest, QueryResponse } from "./types";

export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error implements ApiErrorBody {
  code: string;
  model?: string;
  fix?: string;
  status: number;

  constructor(body: ApiErrorBody, status: number) {
    super(body.message);
    this.code = body.code;
    this.model = body.model;
    this.fix = body.fix;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError(
      {
        code: "network_error",
        message: `Cannot reach the API at ${API_BASE}.`,
        fix: "Start it from rag/: .\\.venv\\Scripts\\python.exe -m uvicorn app.server:app --port 8000",
      },
      0,
    );
  }
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    // non-JSON body (e.g. a proxy error page)
  }
  if (!res.ok) {
    const err = (body as { error?: ApiErrorBody } | null)?.error;
    throw new ApiError(err ?? { code: `http_${res.status}`, message: res.statusText || "Request failed" }, res.status);
  }
  return body as T;
}

export const query = (req: QueryRequest) =>
  request<QueryResponse>("/query", { method: "POST", body: JSON.stringify(req) });

export const health = (deep = false) => request<HealthResponse>(`/health${deep ? "?deep=true" : ""}`);

export const examples = () => request<Example[]>("/examples");

export const artefactUrl = (unitId: string) => `${API_BASE}/artefact/${encodeURIComponent(unitId)}`;
