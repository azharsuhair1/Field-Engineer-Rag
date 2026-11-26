"""Build the gold file data/qa.json from Enginuity Task 2, plus ViDoRe English questions if downloaded (no model calls).

    python -m eval.gold [--seed 7]

Each question gets one figure target and one or two table targets, with real data-2 pages.
The dev/test split is grouped by figure, so one diagram never sits in both halves.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from app.config import get_settings
from app.ingest import ENGINUITY_T2_DIR, ENGINUITY_T2_MAPPING, enginuity_t2_unit_ids

STRAY_CAPTION = re.compile(r"\s*Figure \d+ of \d+\s+[—–-].*$", re.S)
_PART = re.compile(r"\b(part number|stock number|nsn|p/n|what part|description and quantity|how many)\b", re.I)
_INCLUDED = re.compile(r"\b(includ\w*|come with|comes with|separate\w*|sold|kit|set|individual\w*|purchase|"
                       r"supplied|complete assembly)\b", re.I)
_REPLACE = re.compile(r"\b(replac\w*|check\w*|inspect\w*|reus\w*|worn|wear)\b", re.I)


def question_kind(question: str) -> str:
    if _PART.search(question):
        return "part_number"
    if _INCLUDED.search(question):
        return "included_or_separate"
    if _REPLACE.search(question):
        return "replace_or_check"
    return "other"


def clean_context(context: str) -> str:
    return STRAY_CAPTION.sub("", context).strip()


def build_gold(qa: list[dict], mapping: dict, seed: int = 7, dev_fraction: float = 0.5) -> list[dict]:
    ids = enginuity_t2_unit_ids(mapping)
    figures = sorted({Path(r["figure"]).stem for r in qa})
    shuffled = figures[:]
    random.Random(seed).shuffle(shuffled)
    dev = set(shuffled[: round(len(shuffled) * dev_fraction)])

    gold = []
    for n, rec in enumerate(qa, start=1):
        fig = Path(rec["figure"]).stem
        targets = []
        for stem, utype, section in [(fig, "figure", "figures")] + [(Path(t).stem, "table", "tables")
                                                                     for t in rec["tsv"]]:
            m = mapping[section].get(stem)
            if not m or stem not in ids:
                raise ValueError(f"{stem} has no page mapping; rerun scripts/map_enginuity_pages.py")
            targets.append({"type": utype, "unit_id": ids[stem], "document_id": m["document_id"],
                            "page": m["page"], "source_item": f"enginuity-t2/{stem}"})
        gold.append({
            "id": f"ent-q{n:03d}",
            "source": "enginuity-t2",
            "question": rec["question"].strip(),
            "answer": rec["answer"].strip(),
            "context": clean_context(rec["context"]),
            "context_was_cleaned": clean_context(rec["context"]) != rec["context"].strip(),
            "targets": targets,
            "question_kind": question_kind(rec["question"]),
            "split": "dev" if fig in dev else "test",
            "figure_group": fig,
        })
    return gold


def gold_path() -> Path:
    return get_settings().data_dir / "qa.json"


def load_gold(path: Path | None = None) -> list[dict]:
    path = path or gold_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m eval.gold")
    return json.loads(path.read_text(encoding="utf-8"))


def summary(gold: list[dict]) -> dict:
    return {
        "questions": len(gold),
        "by_source": dict(Counter(g.get("source", "enginuity-t2") for g in gold)),
        "targets_by_type": dict(Counter(t["type"] for g in gold for t in g["targets"])),
        "questions_with_type": {t: sum(any(x["type"] == t for x in g["targets"]) for g in gold)
                                for t in ("text", "figure", "table")},
        "question_kind": dict(Counter(g["question_kind"] for g in gold)),
        "split": dict(Counter(g["split"] for g in gold)),
        "contexts_cleaned": sum(g["context_was_cleaned"] for g in gold),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build data/qa.json from Enginuity Task 2")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    settings = get_settings()
    src = settings.data_dir / ENGINUITY_T2_DIR / "qa_dataset.json"
    if not src.exists():
        print(f"{src} missing: run python scripts/download_data.py --tiers A", file=sys.stderr)
        return 2
    gold = build_gold(json.loads(src.read_text(encoding="utf-8")),
                      json.loads(ENGINUITY_T2_MAPPING.read_text(encoding="utf-8")), seed=args.seed)
    from eval.vidore import VIDORE_DIR, build_vidore_gold, load_corpus_map, local_docs, read_vidore

    if (settings.data_dir / VIDORE_DIR / "qrels").exists():
        queries, qrels = read_vidore(settings.data_dir)
        vgold, vstats = build_vidore_gold(queries, qrels, load_corpus_map(), local_docs(settings.data_dir),
                                          seed=args.seed)
        gold += vgold
        print(f"ViDoRe: {json.dumps(vstats)}")
    else:
        print("ViDoRe labels not downloaded (python scripts/download_data.py --tiers C): Enginuity questions only.")
    out = gold_path()
    out.write_text(json.dumps(gold, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary(gold), indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
