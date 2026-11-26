import type { UnitType } from "@/lib/types";

const STYLES: Record<UnitType, string> = {
  figure: "bg-violet-100 text-violet-800 dark:bg-violet-950 dark:text-violet-200",
  table: "bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-200",
  text: "bg-stone-200 text-stone-800 dark:bg-stone-800 dark:text-stone-200",
};

export default function TypeBadge({ type }: { type: UnitType }) {
  return (
    <span className={`inline-block rounded px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ${STYLES[type]}`}>
      {type}
    </span>
  );
}
