"use client";

import { useState } from "react";

import type { SourceItem } from "@/lib/types";

import TypeBadge from "./TypeBadge";

/** Every retrieved unit, visible by default: this is the trust mechanism. */
export default function SourcesPanel({ sources }: { sources: SourceItem[] }) {
  const [open, setOpen] = useState(true);
  return (
    <section aria-label="Sources" className="rounded-lg border border-stone-300 dark:border-stone-700">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between px-3 py-2 text-left text-sm font-semibold"
      >
        <span>Sources ({sources.length})</span>
        <span aria-hidden className="text-stone-500">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        <ol className="divide-y divide-stone-200 dark:divide-stone-800">
          {sources.map((s) => (
            <li
              key={`${s.rank}-${s.unit_id}`}
              className={`px-3 py-2 text-sm ${
                s.cited ? "bg-emerald-50 ring-1 ring-inset ring-emerald-300 dark:bg-emerald-950/30 dark:ring-emerald-800" : ""
              } ${s.sourced ? "" : "opacity-60"}`}
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs text-stone-500">#{s.rank}</span>
                <TypeBadge type={s.type} />
                <span className="font-mono text-xs">{s.score.toFixed(2)}</span>
                {s.cited && <span className="text-xs font-semibold text-emerald-700 dark:text-emerald-400">cited</span>}
                {!s.sourced && <span className="text-xs font-semibold text-red-700 dark:text-red-400">no page — not used</span>}
              </div>
              <p className="mt-1 break-all font-mono text-xs text-stone-700 dark:text-stone-300">
                {s.document_id ?? "?"} › {s.page != null ? `p.${s.page}` : "no page"} › {s.unit_id ?? "?"}
              </p>
              <p className="mt-1 line-clamp-2 text-xs text-stone-600 dark:text-stone-400">{s.snippet}</p>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
