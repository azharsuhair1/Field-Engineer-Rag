"""Model readiness check (brief T1): one tiny call per role, plus the vector store.

    python scripts/check_models.py [--roles embed,vision,text,figure] [--skip-db]

Exit codes: 0 all OK, 1 a check failed, 2 configuration error (e.g. missing key).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings, get_settings  # noqa: E402
from app.diagnostics import (  # noqa: E402
    ROLE_LABELS, ROLES, check_api_key, check_vector_db, run_readiness, save_results,
)
from app.errors import RagError  # noqa: E402
from app.openrouter import OpenRouterClient  # noqa: E402


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roles", default=",".join(ROLES), help="comma-separated subset of " + ",".join(ROLES))
    parser.add_argument("--skip-db", action="store_true", help="skip the vector store check")
    args = parser.parse_args(argv)
    roles = tuple(r.strip() for r in args.roles.split(",") if r.strip())
    unknown = set(roles) - set(ROLES)
    if unknown:
        parser.error(f"unknown roles: {', '.join(sorted(unknown))}")

    try:
        settings = settings or get_settings()
    except Exception as e:  # invalid .env values
        print(f"CONFIG ERROR: could not load settings: {e}", file=sys.stderr)
        return 2

    key = check_api_key(settings)
    if not key.ok:
        print(f"CONFIG ERROR: {key.detail}\n  Fix: {key.fix}", file=sys.stderr)
        if not args.skip_db:
            db = check_vector_db(settings)
            note = db.detail + (f" — Fix: {db.fix}" if db.fix and not db.ok else "")
            print(f"Vector DB ({settings.vector_backend}): {'OK' if db.ok else 'FAIL'} — {note}")
        return 2

    try:
        info = OpenRouterClient(settings).key_info()
        daily = info.get("free_model_daily_requests") or {}
        print(f"Key OK. Free-model daily requests: used {daily.get('used', '?')}, "
              f"limit {daily.get('limit', '?')}, remaining {daily.get('remaining', '?')}.")
    except RagError as e:
        print(f"CONFIG ERROR: {e.message}\n  Fix: {e.fix}", file=sys.stderr)
        return 2
    except Exception as e:  # network trouble: still try the model calls
        print(f"(could not read key info: {type(e).__name__}: {e})")

    results = run_readiness(settings, roles, include_db=not args.skip_db)
    save_results(settings, results)

    print("\n| Role | Slug | Call OK? | Time (ms) | Notes / error |")
    print("|---|---|---|---|---|")
    for r in results:
        if r.name.startswith("model:"):
            role = r.name.split(":", 1)[1]
            note = r.detail + (f" — Fix: {r.fix}" if r.fix and not r.ok else "")
            print(f"| {ROLE_LABELS[role]} | {r.model} | {'OK' if r.ok else 'FAIL'} | {r.ms} | {_cell(note)} |")
    db = next((r for r in results if r.name == "vector_db"), None)
    if db:
        note = db.detail + (f" — Fix: {db.fix}" if db.fix and not db.ok else "")
        print(f"\nVector DB ({settings.vector_backend}): {'OK' if db.ok else 'FAIL'} — {note}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
