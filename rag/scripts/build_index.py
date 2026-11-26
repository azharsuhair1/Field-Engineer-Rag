"""Build the index: ingest > enrich (captions) > embed > upsert > data/index_report.json.

    python scripts/build_index.py --corpus enginuity-t2 --reset
    python scripts/build_index.py --corpus enginuity-t2 --dry-run      # estimate model calls only

Exit codes: 0 OK, 2 configuration error, 3 call budget needs --yes, 4 upstream model error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.errors import ConfigError, RagError, UpstreamModelError  # noqa: E402
from app.ingest import load_corpus  # noqa: E402
from app.openrouter import OpenRouterClient  # noqa: E402
from app.pipeline import build_index, estimate_calls, report_path, spot_check  # noqa: E402
from app.store import make_store  # noqa: E402

BUDGET_PROMPT_THRESHOLD = 50


def _fail(e: RagError, code: int) -> int:
    print(f"{e.code.upper()}: {e.message}" + (f"\n  Fix: {e.fix}" if e.fix else ""), file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", action="append", help="corpus to index (repeatable); default enginuity-t2")
    parser.add_argument("--reset", action="store_true", help="drop and recreate the collection first")
    parser.add_argument("--backend", choices=["qdrant", "memory"], help="override VECTOR_BACKEND")
    parser.add_argument("--dry-run", action="store_true", help="ingest and estimate model calls, then stop")
    parser.add_argument("--yes", action="store_true", help=f"allow builds over {BUDGET_PROMPT_THRESHOLD} calls")
    parser.add_argument("--spot-check", type=int, default=5, metavar="N", help="random units to print (0 = off)")
    args = parser.parse_args(argv)
    corpora = args.corpus or ["enginuity-t2"]

    settings = get_settings()
    if args.backend:
        settings = settings.model_copy(update={"vector_backend": args.backend})
    try:
        client = OpenRouterClient(settings)
        ingested = [load_corpus(c, settings) for c in corpora]
    except ConfigError as e:
        return _fail(e, 2)
    except FileNotFoundError as e:
        print(f"MISSING DATA: {e}", file=sys.stderr)
        return 2

    est = estimate_calls(ingested, client, settings)
    n_units = sum(len(r.units) for r in ingested)
    print(f"Ingested {n_units} units from {', '.join(corpora)}; "
          f"{sum(len(r.rejected) for r in ingested)} rejected at ingest.")
    print("Index variant: " + ", ".join(f"{k.upper()}={v}" for k, v in settings.index_variant().items()))
    print(f"Estimated model calls: {est['caption']} caption + {est['embed']} embedding = {est['total']}.")
    if args.dry_run:
        return 0
    if est["total"] > BUDGET_PROMPT_THRESHOLD and not args.yes:
        print(f"This build needs more than {BUDGET_PROMPT_THRESHOLD} calls. Re-run with --yes to proceed.",
              file=sys.stderr)
        return 3

    try:
        store = make_store(settings)
        report = build_index(settings, corpora, reset=args.reset, client=client, store=store, ingested=ingested)
    except ConfigError as e:
        return _fail(e, 2)
    except UpstreamModelError as e:
        return _fail(e, 4)

    print(f"\nIndex: {store.describe()}")
    print(f"Units by type: {report['units_by_type']}")
    print(f"Model calls: {report['model_calls']}  cache hits: {report['cache_hits']}  retries: {report['retries']}")
    print(f"Timings (s): {report['timings_s']}")
    print(f"Rejected ({len(report['rejected'])}):")
    for r in report["rejected"]:
        print(f"  - {r.get('unit_id') or r.get('source')}: {r['reason']}")
    print(f"Report: {report_path(settings)}")
    if args.spot_check > 0:
        print(f"\nProvenance spot-check ({args.spot_check} random units):")
        print("\n".join(spot_check(store, settings.data_dir, args.spot_check)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
