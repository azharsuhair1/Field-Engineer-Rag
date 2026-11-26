"use client";

import { useCallback, useEffect, useState } from "react";

import { ApiError, health } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

const POLL_MS = 30_000;

export default function StatusBadge() {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [open, setOpen] = useState(false);
  const [checking, setChecking] = useState(false);

  const load = useCallback(async (deep = false) => {
    try {
      setData(await health(deep));
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e : new ApiError({ code: "unknown", message: String(e) }, 0));
    }
  }, []);

  useEffect(() => {
    // Initial fetch plus a 30 s poll; setState happens after the request resolves.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
    const id = setInterval(() => void load(), POLL_MS);
    return () => clearInterval(id);
  }, [load]);

  const failing = data?.checks.find((c) => !c.ok);
  let tone = "bg-stone-200 text-stone-700 dark:bg-stone-800 dark:text-stone-300";
  let text = "Checking…";
  if (error) {
    tone = "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-200";
    text = "API unreachable";
  } else if (data && data.status === "ok") {
    tone = "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200";
    text = "Healthy";
  } else if (data) {
    tone = "bg-amber-100 text-amber-900 dark:bg-amber-950 dark:text-amber-200";
    text = `Degraded: ${failing?.name ?? "check"}${failing?.fix ? ` — ${failing.fix}` : ""}`;
  }

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className={`max-w-[min(28rem,80vw)] truncate rounded-full px-3 py-1 text-xs font-semibold ${tone}`}
        title={text}
      >
        <span aria-hidden className="mr-1">●</span>
        {text}
      </button>
      {open && (
        <div className="absolute right-0 z-20 mt-2 w-[min(30rem,92vw)] rounded-lg border border-stone-300 bg-white p-3 text-xs shadow-lg dark:border-stone-700 dark:bg-stone-900">
          {error ? (
            <p className="break-words">
              {error.message}
              {error.fix && <><br /><span className="font-semibold">Fix: </span>{error.fix}</>}
            </p>
          ) : (
            <ul className="space-y-1.5">
              {data?.checks.map((c) => (
                <li key={c.name} className="break-words">
                  <span className={c.ok ? "text-emerald-700 dark:text-emerald-400" : "text-red-700 dark:text-red-400"}>
                    {c.ok ? "✓" : "✗"}
                  </span>{" "}
                  <span className="font-semibold">{c.name}</span>
                  {c.detail && <span className="text-stone-600 dark:text-stone-400"> — {c.detail}</span>}
                  {!c.ok && c.fix && <div className="ml-4 text-stone-700 dark:text-stone-300">Fix: {c.fix}</div>}
                </li>
              ))}
            </ul>
          )}
          {data?.index?.built_at && (
            <p className="mt-2 text-stone-500">
              Index built {data.index.built_at}:{" "}
              {Object.entries(data.index.units_by_type).map(([t, n]) => `${n} ${t}`).join(", ")}
            </p>
          )}
          <button
            type="button"
            disabled={checking}
            onClick={async () => {
              setChecking(true);
              await load(true);
              setChecking(false);
            }}
            className="mt-2 rounded border border-stone-300 px-2 py-1 hover:bg-stone-100 disabled:opacity-50 dark:border-stone-700 dark:hover:bg-stone-800"
          >
            {checking ? "Checking models…" : "Run deep check (4 model calls)"}
          </button>
        </div>
      )}
    </div>
  );
}
