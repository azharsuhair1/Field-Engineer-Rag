"""ViDoRe v3 Industrial gold questions (English only), with page-level targets. No model calls.

qrels name pages by corpus_id; eval/vidore_corpus_map.json (scripts/map_vidore_pages.py) turns them into
(document, 1-based PDF page). ViDoRe has no unit ids, so its targets are page-level and must be scored in the
`page` or `page+type` match modes, never as unit hits (the brief's warning).

Only questions whose relevant pages ALL lie in PDFs we have locally are kept, so no question is unanswerable
by construction.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from app.config import RAG_DIR

VIDORE_DIR = Path("raw") / "vidore"
CORPUS_MAP = RAG_DIR / "eval" / "vidore_corpus_map.json"

# qrel content types -> our unit types. Other / N/A carry no type: they count in `page` mode only.
CONTENT_TYPE = {"Text": "text", "Table": "table", "Image": "figure", "Infographic": "figure", "Chart": "figure"}


def read_vidore(data_dir: Path) -> tuple[list[dict], list[dict]]:
    import pyarrow.parquet as pq

    root = data_dir / VIDORE_DIR
    queries = pq.read_table(root / "queries" / "test-00000-of-00001.parquet").to_pylist()
    qrels = pq.read_table(root / "qrels" / "test-00000-of-00001.parquet").to_pylist()
    return queries, qrels


def local_docs(data_dir: Path) -> set[str]:
    return {p.stem for p in (data_dir / VIDORE_DIR / "pdfs").glob("*.pdf")}


def page_targets(rel: dict, corpus: dict) -> list[dict]:
    loc = corpus[str(rel["corpus_id"])]
    types = sorted({CONTENT_TYPE[c] for c in rel.get("content_type") or [] if c in CONTENT_TYPE})
    base = {"unit_id": None, "document_id": loc["doc_id"], "page": loc["page"], "relevance": rel["score"],
            "source_item": f"vidore/corpus/{rel['corpus_id']}"}
    return [{**base, "type": t} for t in types] or [{**base, "type": None}]


def build_vidore_gold(queries: list[dict], qrels: list[dict], corpus: dict, available: set[str],
                      seed: int = 7, dev_fraction: float = 0.5) -> tuple[list[dict], dict]:
    english = {q["query_id"]: q for q in queries if q["language"] == "english"}
    rels: dict[int, list[dict]] = {}
    for r in qrels:
        if r["query_id"] in english and r["score"] >= 1:
            rels.setdefault(r["query_id"], []).append(r)
    kept, skipped = [], 0
    for qid in sorted(rels):
        docs = {corpus[str(r["corpus_id"])]["doc_id"] for r in rels[qid]}
        if not docs <= available:
            skipped += 1
            continue
        kept.append(qid)
    shuffled = kept[:]
    random.Random(seed).shuffle(shuffled)
    dev = set(shuffled[: round(len(shuffled) * dev_fraction)])
    gold = []
    for qid in kept:
        q = english[qid]
        targets = [t for r in sorted(rels[qid], key=lambda r: r["corpus_id"]) for t in page_targets(r, corpus)]
        gold.append({
            "id": f"vid-q{qid:04d}",
            "source": "vidore",
            "question": q["query"].strip(),
            "answer": (q.get("answer") or "").strip(),
            "context": " | ".join(a.strip() for a in q.get("raw_answers") or []),
            "context_was_cleaned": False,
            "targets": targets,
            "question_kind": (q.get("query_types") or ["other"])[0],
            "split": "dev" if qid in dev else "test",
            "match_modes": ["page+type", "page"],
        })
    stats = {"english_with_qrels": len(rels), "kept_all_pages_local": len(kept), "skipped_not_local": skipped,
             "documents": sorted(available)}
    return gold, stats


def load_corpus_map(path: Path = CORPUS_MAP) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python scripts/map_vidore_pages.py")
    return json.loads(path.read_text(encoding="utf-8"))["corpus"]
