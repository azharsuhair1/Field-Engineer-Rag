"""Show the provenance fence (E4.2): good units are written, deliberately broken ones are rejected and logged.

    python scripts/provenance_demo.py [--backend memory|qdrant]

Uses random vectors (no model calls) and a separate demo collection / folder, so the real index is untouched.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.errors import RagError  # noqa: E402
from app.schemas import Provenance, Unit, make_unit_id  # noqa: E402
from app.store import MemoryStore, QdrantStore, index_meta_from_settings  # noqa: E402


def demo_units() -> list[tuple[str, Unit]]:
    def u(label: str, utype: str, doc, page, uid) -> tuple[str, Unit]:
        return label, Unit(type=utype, search_text=f"demo {label}",
                           provenance=Provenance(document_id=doc, page=page, unit_id=uid,
                                                 source_path=f"demo/{label.replace(' ', '_')}"))

    return [
        u("good figure", "figure", "data-2", 28, make_unit_id("data-2", 28, "figure", 1)),
        u("good table", "table", "data-2", 29, make_unit_id("data-2", 29, "table", 1)),
        u("broken: no page", "figure", "data-2", None, "data-2:p????:figure:002"),
        u("broken: no document", "table", None, 30, "unknown:p0030:table:001"),
        u("broken: no unit id", "text", "data-2", 31, None),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["memory", "qdrant"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="LOG %(levelname)s %(name)s: %(message)s")

    s = get_settings()
    backend = args.backend or s.vector_backend
    meta = index_meta_from_settings(s)
    dims = 8
    try:
        if backend == "memory":
            store = MemoryStore(s.data_dir / "index_demo", index_meta=meta)
        else:
            store = QdrantStore(f"{s.qdrant_collection}__provenance_demo", url=s.qdrant_url, index_meta=meta)
        store.reset(dims)
    except Exception as e:
        msg = e.message if isinstance(e, RagError) else f"{type(e).__name__}: {e}"
        print(f"Cannot open the {backend} store: {msg}\nTry: python scripts/provenance_demo.py --backend memory",
              file=sys.stderr)
        return 2

    labelled = demo_units()
    rng = np.random.default_rng(7)
    result = store.upsert([u for _, u in labelled], [rng.normal(size=dims).tolist() for _ in labelled])

    print(f"\nBackend: {store.describe()}")
    print(f"Accepted ({len(result.accepted)}): " + ", ".join(result.accepted))
    print(f"Rejected ({len(result.rejected)}):")
    for r in result.rejected:
        print(f"  - unit_id={r.unit_id!r} source={r.source!r}: {r.reason}")
    print(f"Stored counts by type: {store.count_by_type()}")
    return 0 if len(result.accepted) == 2 and len(result.rejected) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
