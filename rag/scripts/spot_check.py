"""Print N random units from the index for the human provenance spot-check (E2.3). No model calls.

    python scripts/spot_check.py --n 5 [--seed 1] [--backend memory]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.errors import ConfigError  # noqa: E402
from app.pipeline import spot_check  # noqa: E402
from app.store import make_store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--backend", choices=["qdrant", "memory"])
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.backend:
        settings = settings.model_copy(update={"vector_backend": args.backend})
    try:
        store = make_store(settings)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e.message}\n  Fix: {e.fix}", file=sys.stderr)
        return 2
    print(f"{store.describe()}\n")
    print("\n".join(spot_check(store, settings.data_dir, args.n, args.seed)) or "(index is empty)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
