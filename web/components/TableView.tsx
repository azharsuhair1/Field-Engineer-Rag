import type { TableData } from "@/lib/types";

const label = (c: string) => c.replace(/_/g, " ");

/** The exact structured rows, as a real table. Rows whose values the answer quotes are highlighted. */
export default function TableView({ table, highlight = "" }: { table: TableData; highlight?: string }) {
  const quoted = (row: string[]) =>
    highlight !== "" && row.some((cell) => cell.trim().length >= 4 && highlight.includes(cell.trim()));
  return (
    <div className="overflow-x-auto rounded-lg border border-stone-300 dark:border-stone-700">
      <table className="min-w-full text-sm">
        {table.caption && (
          <caption className="px-3 py-2 text-left text-xs font-medium text-stone-600 dark:text-stone-400">
            {table.caption}
          </caption>
        )}
        <thead className="bg-stone-100 dark:bg-stone-800">
          <tr>
            {table.columns.map((c) => (
              <th key={c} scope="col" className="whitespace-nowrap px-3 py-2 text-left font-semibold uppercase tracking-wide text-xs">
                {label(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row, i) => (
            <tr
              key={i}
              className={`border-t border-stone-200 dark:border-stone-800 ${
                quoted(row) ? "bg-amber-100 dark:bg-amber-900/40" : ""
              }`}
            >
              {row.map((cell, j) => (
                <td key={j} className="whitespace-nowrap px-3 py-1.5 font-mono text-[13px]">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
