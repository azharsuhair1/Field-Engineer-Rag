"use client";

import { useState } from "react";

import type { Example, UnitType } from "@/lib/types";

interface Props {
  examples: Example[];
  loading: boolean;
  onSubmit: (question: string, typeFilter: UnitType | null) => void;
}

const FILTERS: { value: "" | UnitType; label: string }[] = [
  { value: "", label: "All types" },
  { value: "text", label: "Text" },
  { value: "figure", label: "Figure" },
  { value: "table", label: "Table" },
];

export default function QueryBox({ examples, loading, onSubmit }: Props) {
  const [question, setQuestion] = useState("");
  const [filter, setFilter] = useState<"" | UnitType>("");

  const submit = (q: string) => {
    if (!q.trim() || loading) return;
    onSubmit(q.trim(), filter || null);
  };

  return (
    <section aria-label="Ask a question" className="space-y-3">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit(question);
        }}
        className="flex flex-col gap-2 sm:flex-row"
      >
        <label htmlFor="q" className="sr-only">Question</label>
        <input
          id="q"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={loading}
          placeholder="e.g. Show the water pump assembly diagram"
          className="min-w-0 flex-1 rounded-lg border border-stone-300 bg-white px-3 py-2 text-base outline-none focus:border-stone-500 focus:ring-2 focus:ring-stone-300 disabled:opacity-60 dark:border-stone-700 dark:bg-stone-900 dark:focus:ring-stone-700"
        />
        <div className="flex gap-2">
          <label htmlFor="type" className="sr-only">Type filter</label>
          <select
            id="type"
            value={filter}
            onChange={(e) => setFilter(e.target.value as "" | UnitType)}
            disabled={loading}
            className="rounded-lg border border-stone-300 bg-white px-2 py-2 text-sm dark:border-stone-700 dark:bg-stone-900"
          >
            {FILTERS.map((f) => (
              <option key={f.value} value={f.value}>{f.label}</option>
            ))}
          </select>
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="rounded-lg bg-stone-900 px-4 py-2 text-sm font-semibold text-white hover:bg-stone-700 disabled:opacity-50 dark:bg-stone-100 dark:text-stone-900 dark:hover:bg-stone-300"
          >
            {loading ? "Asking…" : "Ask"}
          </button>
        </div>
      </form>
      {examples.length > 0 && (
        <div className="flex flex-wrap gap-2" aria-label="Example questions">
          {examples.map((ex) => (
            <button
              key={ex.question}
              type="button"
              disabled={loading}
              onClick={() => {
                setQuestion(ex.question);
                submit(ex.question);
              }}
              title={ex.question}
              className="max-w-full truncate rounded-full border border-stone-300 bg-white px-3 py-1 text-xs hover:bg-stone-100 disabled:opacity-50 sm:max-w-[22rem] dark:border-stone-700 dark:bg-stone-900 dark:hover:bg-stone-800"
            >
              <span className="mr-1 font-semibold uppercase text-stone-500">
                {ex.type === "out_of_scope" ? "refuse?" : ex.type}
              </span>
              {ex.question}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
