// Mirrors rag/app/schemas.py (API request/response models). Keep the two in sync.

export type UnitType = "text" | "figure" | "table";

export interface TableData {
  columns: string[];
  rows: string[][];
  caption: string | null;
}

export interface QueryRequest {
  question: string;
  k?: number | null;
  type_filter?: UnitType | null;
  generate?: boolean;
}

export interface SourceItem {
  rank: number;
  unit_id: string | null;
  type: UnitType;
  score: number;
  document_id: string | null;
  page: number | null;
  label: string;
  snippet: string;
  cited: boolean;
  sourced: boolean;
}

export interface Citation {
  document_id: string;
  page: number;
  unit_id: string;
  label: string;
}

export interface Artefact {
  unit_id: string;
  type: UnitType;
  url: string | null;
  table: TableData | null;
  text: string | null;
}

export interface QueryResponse {
  status: "answered" | "abstained" | "retrieved";
  answer_type: UnitType | null;
  answer_text: string | null;
  artefact: Artefact | null;
  citation: Citation | null;
  sources: SourceItem[];
  abstain_reason: string | null;
  timings_ms: Record<string, number>;
  model_calls: number;
  models_used: Record<string, string>;
  meta: Record<string, unknown>;
}

export interface HealthCheck {
  name: string;
  ok: boolean;
  detail: string;
  fix?: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  checks: HealthCheck[];
  index: { built_at: string | null; units_by_type: Record<string, number> };
}

export interface Example {
  question: string;
  type: UnitType | "out_of_scope";
}

export interface ApiErrorBody {
  code: string;
  message: string;
  model?: string;
  fix?: string;
}
