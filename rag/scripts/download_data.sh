#!/usr/bin/env bash
# Download the lab corpora (brief section 7). Run from rag/. Windows: use scripts/download_data.py.
set -euo pipefail
RAW="data/raw"

# Tier A: Enginuity Task 2 (~6.6 MB)
hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-2-question-answering/*" --local-dir "$RAW/enginuity"

# Tier B: Task 1 source PDFs (~122 MB) and the human-validated figures
hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-1-component-identification/pdfs/*" --local-dir "$RAW/enginuity"
hf download enginuity2025/enginuity-bench --repo-type dataset \
  --include "task-1-component-identification/human-validation-set/*" --local-dir "$RAW/enginuity"

# Tier C (optional): ViDoRe v3 Industrial labels + small PDFs, pinned revision
if [[ "${1:-}" == "--with-vidore" ]]; then
  python -c "
from huggingface_hub import snapshot_download
snapshot_download('vidore/vidore_v3_industrial', repo_type='dataset',
    revision='233d20721f4deb392a09a86cca01761adbc91157', local_dir='$RAW/vidore',
    allow_patterns=['queries/*', 'qrels/*', 'documents_metadata/*', 'pdfs/metadata.csv',
                    'pdfs/TO_1-1-3.pdf', 'pdfs/TO_1-1-8.pdf', 'pdfs/TO_00-25-234.pdf',
                    'pdfs/TO_00-25-172CL-*.pdf'])
"
fi
