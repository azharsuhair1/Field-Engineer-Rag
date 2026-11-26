"""Download the lab corpora (brief section 7) into rag/data/raw/.

    python scripts/download_data.py              # tiers A and B (Enginuity Task 2 + Task 1 PDFs)
    python scripts/download_data.py --tiers A,B,C

Tier A: Enginuity Task 2 (~6.6 MB). Tier B: Task 1 PDFs (~122 MB) + human-validation set.
Tier C: ViDoRe v3 Industrial labels + small PDFs (~14 MB), pinned revision.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

ENGINUITY = "enginuity2025/enginuity-bench"
VIDORE = "vidore/vidore_v3_industrial"
VIDORE_REVISION = "233d20721f4deb392a09a86cca01761adbc91157"

TIERS = {
    "A": dict(repo_id=ENGINUITY, local_dir=RAW / "enginuity",
              allow_patterns=["task-2-question-answering/*"]),
    "B": dict(repo_id=ENGINUITY, local_dir=RAW / "enginuity",
              allow_patterns=["task-1-component-identification/pdfs/*",
                              "task-1-component-identification/human-validation-set/*"]),
    "C": dict(repo_id=VIDORE, local_dir=RAW / "vidore", revision=VIDORE_REVISION,
              allow_patterns=["queries/*", "qrels/*", "documents_metadata/*", "pdfs/metadata.csv",
                              "pdfs/TO_1-1-3.pdf", "pdfs/TO_1-1-8.pdf", "pdfs/TO_00-25-234.pdf",
                              "pdfs/TO_00-25-172CL-*.pdf"]),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download lab corpora")
    parser.add_argument("--tiers", default="A,B", help="comma-separated: A, B, C")
    args = parser.parse_args(argv)
    tiers = [t.strip().upper() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in TIERS:
            parser.error(f"unknown tier {t!r}")
    for t in tiers:
        spec = dict(TIERS[t])
        local_dir = spec.pop("local_dir")
        print(f"Tier {t}: {spec['repo_id']} -> {local_dir}")
        snapshot_download(repo_type="dataset", local_dir=str(local_dir), **spec)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
