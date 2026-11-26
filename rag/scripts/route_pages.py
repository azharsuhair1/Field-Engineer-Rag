"""Route a PDF's pages and extract regions, with no model calls (Stage 1 evidence).

    python scripts/route_pages.py pdf:data-7
    python scripts/route_pages.py pdf:data-7:28-60 --show 3

Prints pages per class, the OCR gate result, units per type, review-queue items and samples.
Per-page signals are saved to data/routing/<doc>_pages.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.enrich import linearise_table  # noqa: E402
from app.errors import ConfigError  # noqa: E402
from app.ingest import load_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", help="e.g. pdf:data-7 or pdf:data-7:28-60")
    parser.add_argument("--show", type=int, default=2, help="sample units to print per type")
    args = parser.parse_args(argv)
    settings = get_settings()
    try:
        res = load_corpus(args.corpus, settings)
    except (ConfigError, FileNotFoundError) as e:
        print(f"ERROR: {getattr(e, 'message', e)}" + (f"\n  Fix: {e.fix}" if getattr(e, 'fix', None) else ""),
              file=sys.stderr)
        return 2

    print(f"Corpus {res.corpus}")
    print("\n| Page class | Pages |\n|---|---|")
    for cls in ("native", "mixed", "scanned", "blank"):
        print(f"| {cls} | {res.pages_by_class.get(cls, 0)} |")
    print(f"| total | {sum(res.pages_by_class.values())} |")
    print(f"\nOCR: {res.ocr['pages_ocrd']} scanned pages OCR'd, {res.ocr['pages_failed']} failed the gate "
          f"(mean_conf >= {settings.ocr_min_conf}, garbled <= {settings.ocr_max_garbled})")
    print(f"Units by type: {dict(Counter(u.type for u in res.units))}")
    print(f"Extraction stats: {res.stats}")
    print(f"Rejected ({len(res.rejected)}):")
    for r in res.rejected:
        print(f"  - {r.source}: {r.reason}")

    for utype in ("figure", "table", "text"):
        sample = [u for u in res.units if u.type == utype][: args.show]
        for u in sample:
            p = u.provenance
            print(f"\n--- [{utype}] {p.document_id} › p.{p.page} › {p.unit_id}  bbox={p.bbox}")
            if utype == "figure":
                print(f"    title: {u.meta.get('manual_title')}  linked: {u.meta.get('linked_unit_ids')}  "
                      f"file: {u.artefact_path}")
            elif utype == "table":
                print("    " + "\n    ".join(linearise_table(u.table, p.document_id, p.page,
                                                             u.meta.get("section")).splitlines()[:6]))
                print(f"    rows: {len(u.table.rows)}  linked: {u.meta.get('linked_unit_ids')}")
            else:
                print(f"    {u.text[:300]}{'…' if len(u.text) > 300 else ''}  ({len(u.text.split())} words)")

    queue = settings.data_dir / "review_queue"
    items = sorted(queue.glob("*.json")) if queue.exists() else []
    if items:
        print(f"\nReview queue ({len(items)} items), first 3:")
        for path in items[:3]:
            d = json.loads(path.read_text(encoding="utf-8"))
            print(f"  - {path.name}: p.{d['page']} conf {d['mean_conf']} garbled {d['garbled_ratio']} | "
                  f"{d['text_sample'][:100]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
