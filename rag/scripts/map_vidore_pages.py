"""Build eval/vidore_corpus_map.json: ViDoRe corpus_id -> (doc_id, 1-based PDF page), at the pinned revision.

    python scripts/map_vidore_pages.py

qrels name pages by corpus_id. The mapping lives in the corpus parquet next to the page images (large), so this
reads only the three small columns (corpus_id, doc_id, page_number_in_doc) with HTTP range requests; no images
are downloaded. Corpus rows are NOT in document/page order, so the mapping must be read, never inferred.
page_number_in_doc is 0-based in the dataset; the map stores 1-based PDF pages to match our provenance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.download_data import VIDORE, VIDORE_REVISION  # noqa: E402

OUT = ROOT / "eval" / "vidore_corpus_map.json"
COLUMNS = ["corpus_id", "doc_id", "page_number_in_doc"]


def main() -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    base = f"datasets/{VIDORE}@{VIDORE_REVISION}"
    files = sorted(p for p in fs.glob(f"{base}/corpus/*.parquet"))
    if not files:
        print(f"no corpus parquet files found under {base}/corpus", file=sys.stderr)
        return 2
    rows = []
    for path in files:
        with fs.open(path, "rb", block_size=1 << 20) as f:
            rows += pq.read_table(f, columns=COLUMNS).to_pylist()
        print(f"read {path.split('/')[-1]}: {len(rows)} rows so far")
    mapping = {str(r["corpus_id"]): {"doc_id": r["doc_id"], "page": int(r["page_number_in_doc"]) + 1} for r in rows}
    if len(mapping) != len(rows):
        print(f"duplicate corpus ids: {len(rows)} rows, {len(mapping)} unique", file=sys.stderr)
        return 2
    OUT.write_text(json.dumps({"dataset": VIDORE, "revision": VIDORE_REVISION, "page_base": 1,
                               "corpus": dict(sorted(mapping.items(), key=lambda kv: int(kv[0])))},
                              indent=0), encoding="utf-8")
    print(f"wrote {OUT} ({len(mapping)} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
