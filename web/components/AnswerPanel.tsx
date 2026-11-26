import { API_BASE } from "@/lib/api";
import type { Artefact, QueryResponse } from "@/lib/types";

import TableView from "./TableView";

function ArtefactView({ artefact, answerText }: { artefact: Artefact; answerText: string }) {
  if (artefact.type === "figure" && artefact.url) {
    const src = `${API_BASE}${artefact.url}`;
    return (
      <a href={src} target="_blank" rel="noreferrer" className="block">
        {/* Plain <img>: the real artefact served by the API (no next/image remote config needed). */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt={`Figure ${artefact.unit_id}`}
          className="mx-auto max-h-[70vh] w-auto max-w-full rounded-lg border border-stone-300 bg-white dark:border-stone-700"
        />
        <span className="mt-1 block text-center text-xs text-stone-500">Open full size</span>
      </a>
    );
  }
  if (artefact.type === "table" && artefact.table) {
    return <TableView table={artefact.table} highlight={answerText} />;
  }
  if (artefact.type === "text" && artefact.text) {
    return (
      <blockquote className="border-l-4 border-stone-400 bg-stone-50 px-4 py-3 text-sm dark:bg-stone-900">
        {artefact.text}
      </blockquote>
    );
  }
  return null;
}

export default function AnswerPanel({ resp }: { resp: QueryResponse }) {
  const t = resp.timings_ms;
  const retrieval = (t.embed ?? 0) + (t.search ?? 0);
  const invalid = (resp.meta?.invalid_citations as string[] | undefined) ?? [];

  return (
    <section aria-label="Answer" className="space-y-4">
      {resp.status === "abstained" && (
        <div role="status" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm dark:border-amber-800 dark:bg-amber-950/40">
          <p className="font-semibold text-amber-900 dark:text-amber-200">No sourced answer</p>
          <p className="mt-1 text-amber-900 dark:text-amber-100">{resp.abstain_reason}</p>
          <p className="mt-1 text-amber-800 dark:text-amber-300">The sources panel lists what was retrieved.</p>
        </div>
      )}

      {resp.artefact && (
        <div className="space-y-2">
          {resp.status === "abstained" && (
            <p className="text-xs font-semibold uppercase tracking-wide text-stone-500">
              Closest match, for reference only (not cited)
            </p>
          )}
          <ArtefactView artefact={resp.artefact} answerText={resp.answer_text ?? ""} />
        </div>
      )}

      {resp.answer_text && <p className="text-base leading-relaxed">{resp.answer_text}</p>}

      {resp.citation && (
        <p className="rounded-md bg-stone-100 px-3 py-2 font-mono text-xs dark:bg-stone-800">
          <span className="font-sans font-semibold">Source: </span>
          {resp.citation.document_id} › p.{resp.citation.page} › {resp.citation.unit_id}
        </p>
      )}

      <p className="text-xs text-stone-500">
        <span
          title={`Retrieval ${retrieval} ms (embed ${t.embed ?? 0} + search ${t.search ?? 0}) · generation ${t.generate ?? 0} ms`}
          className="cursor-help underline decoration-dotted"
        >
          {t.total ?? 0} ms
        </span>{" "}
        · {resp.model_calls} model call{resp.model_calls === 1 ? "" : "s"}
        {resp.models_used.generate && <> · {resp.models_used.generate}</>}
        {invalid.length > 0 && <> · {invalid.length} invalid citation{invalid.length > 1 ? "s" : ""} removed</>}
      </p>
    </section>
  );
}
