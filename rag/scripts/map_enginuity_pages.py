"""Map Enginuity Task 2 figures/tables back to their source PDF pages (decision D1). Run once; commit the output.

    python scripts/map_enginuity_pages.py   ->  eval/enginuity_t2_pages.json

Tables: count each TSV's part numbers found in every PDF page's text layer; best page wins.
Figures: correlate a grayscale thumbnail of the figure with rendered pages just before its table page.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

RAG = Path(__file__).resolve().parent.parent
RAW = RAG / "data" / "raw" / "enginuity"
T2 = RAW / "task-2-question-answering"
PDFS = RAW / "task-1-component-identification" / "pdfs"
OUT = RAG / "eval" / "enginuity_t2_pages.json"
THUMB = (64, 84)


def norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def tsv_part_numbers(path: Path) -> set[str]:
    parts = set()
    for row in list(csv.reader(path.open(encoding="utf-8", newline=""), delimiter="\t"))[1:]:
        cells = row if len(row) >= 2 else re.split(r"\s{2,}", row[0])
        if len(cells) >= 2 and len(norm(cells[1])) >= 5:
            parts.add(norm(cells[1]))
    return parts


def thumb(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("L").resize(THUMB), dtype=float)
    return (a - a.mean()) / (a.std() + 1e-6)


def page_thumb(doc: pymupdf.Document, pno: int) -> np.ndarray:
    pix = doc[pno - 1].get_pixmap(dpi=40, colorspace=pymupdf.csGRAY)
    return thumb(Image.frombytes("L", (pix.width, pix.height), pix.samples))


def figure_title(doc: pymupdf.Document, pno: int) -> str | None:
    for line in doc[pno - 1].get_text().splitlines():
        line = " ".join(line.split())
        if re.match(r"^Figure\s+\d+[A-Z]?\.\s+\S", line):
            return line
    return None


def main() -> int:
    pymupdf.TOOLS.mupdf_display_errors(False)
    print("Reading PDF text layers...")
    pages: dict[tuple[str, int], str] = {}
    docs: dict[str, pymupdf.Document] = {}
    for pdf in sorted(PDFS.glob("*.pdf")):
        doc = pymupdf.open(pdf)
        docs[pdf.stem] = doc
        for i, pg in enumerate(doc, start=1):
            pages[(pdf.stem, i)] = norm(pg.get_text())

    tables: dict[str, dict] = {}
    for tsv in sorted((T2 / "table_data").glob("*.tsv")):
        parts = tsv_part_numbers(tsv)
        ranked = sorted(((sum(p in txt for p in parts), k) for k, txt in pages.items()), reverse=True)
        (hits, (doc_id, page)), (hits2, (doc2, page2)) = ranked[0], ranked[1]
        tables[tsv.stem] = {"document_id": doc_id, "page": page, "part_numbers_matched": hits,
                            "part_numbers_total": len(parts), "runner_up": f"{doc2} p{page2} ({hits2})"}
        print(f"  {tsv.stem}: {doc_id} p{page} ({hits}/{len(parts)})")

    qa = json.loads((T2 / "qa_dataset.json").read_text(encoding="utf-8"))
    fig_tables: dict[str, list[str]] = {}
    for rec in qa:
        fig_tables.setdefault(Path(rec["figure"]).stem, [Path(t).stem for t in rec["tsv"]])

    figures: dict[str, dict] = {}
    for fig_path in sorted((T2 / "figures").iterdir()):
        stem = fig_path.stem
        first_table = tables[sorted(fig_tables[stem])[0]]
        doc_id, tpage = first_table["document_id"], first_table["page"]
        doc = docs[doc_id]
        ft = thumb(Image.open(fig_path))
        scores = sorted(((float((ft * page_thumb(doc, p)).mean()), p)
                         for p in range(max(1, tpage - 6), min(doc.page_count, tpage + 2) + 1)), reverse=True)
        (r1, p1), (r2, p2) = scores[0], scores[1]
        title = figure_title(doc, p1)
        num = re.match(r"Figure\s+(\d+[A-Z]?)", title).group(1) if title else None
        figures[stem] = {"document_id": doc_id, "page": p1, "image_correlation": round(r1, 3),
                         "runner_up": f"p{p2} ({r2:.3f})", "manual_title": title, "figure_number": num,
                         "file": fig_path.name, "tables": fig_tables[stem]}
        print(f"  {stem}: {doc_id} p{p1} r={r1:.2f} | {title}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "source": "enginuity2025/enginuity-bench task-2-question-answering",
        "method": "tables: part-number hits per PDF page text layer; figures: grayscale thumbnail correlation "
                  "with pages before the table page",
        "figures": figures, "tables": tables,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
