import type { ApiErrorBody } from "@/lib/types";

export default function ErrorCard({ error }: { error: ApiErrorBody }) {
  return (
    <div role="alert" className="rounded-lg border border-red-300 bg-red-50 p-4 text-sm dark:border-red-800 dark:bg-red-950/40">
      <p className="font-semibold text-red-800 dark:text-red-200">
        Error <code className="rounded bg-red-100 px-1 dark:bg-red-900">{error.code}</code>
      </p>
      <p className="mt-1 break-words text-red-900 dark:text-red-100">{error.message}</p>
      {error.model && <p className="mt-1 text-red-800 dark:text-red-200">Model: <code>{error.model}</code></p>}
      {error.fix && (
        <p className="mt-2 break-words text-red-900 dark:text-red-100">
          <span className="font-semibold">Fix: </span>
          {error.fix}
        </p>
      )}
    </div>
  );
}
