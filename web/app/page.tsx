"use client";

import { useEffect, useState } from "react";

import AnswerPanel from "@/components/AnswerPanel";
import ErrorCard from "@/components/ErrorCard";
import QueryBox from "@/components/QueryBox";
import SourcesPanel from "@/components/SourcesPanel";
import StatusBadge from "@/components/StatusBadge";
import { ApiError, examples as fetchExamples, query } from "@/lib/api";
import type { ApiErrorBody, Example, QueryResponse, UnitType } from "@/lib/types";

export default function Home() {
  const [examples, setExamples] = useState<Example[]>([]);
  const [loading, setLoading] = useState(false);
  const [resp, setResp] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<ApiErrorBody | null>(null);
  const [asked, setAsked] = useState<string | null>(null);

  useEffect(() => {
    fetchExamples().then(setExamples).catch(() => setExamples([]));
  }, []);

  const ask = async (question: string, typeFilter: UnitType | null) => {
    setLoading(true);
    setError(null);
    setResp(null);
    setAsked(question);
    try {
      setResp(await query({ question, type_filter: typeFilter, generate: true }));
    } catch (e) {
      setError(e instanceof ApiError ? e : { code: "unknown", message: String(e) });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto w-full max-w-6xl px-4 py-6">
      <header className="mb-6 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold">Manual Assistant</h1>
          <p className="text-sm text-stone-600 dark:text-stone-400">
            Ask about the repair manuals. Answers show the real figure or table rows, with the page they came from.
          </p>
        </div>
        <StatusBadge />
      </header>

      <QueryBox examples={examples} loading={loading} onSubmit={ask} />

      <main className="mt-6">
        {asked && (
          <p className="mb-3 text-sm text-stone-500">
            <span className="font-semibold">Question:</span> {asked}
          </p>
        )}
        {loading && (
          <div role="status" className="flex items-center gap-3 py-10 text-sm text-stone-600 dark:text-stone-400">
            <span className="h-5 w-5 animate-spin rounded-full border-2 border-stone-300 border-t-stone-800 dark:border-stone-700 dark:border-t-stone-200" />
            Retrieving and answering…
          </div>
        )}
        {error && <ErrorCard error={error} />}
        {resp && (
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
            <AnswerPanel resp={resp} />
            <SourcesPanel sources={resp.sources} />
          </div>
        )}
        {!asked && !loading && (
          <p className="py-10 text-center text-sm text-stone-500">
            Type a question or pick an example above.
          </p>
        )}
      </main>
    </div>
  );
}
