# Multimodal RAG over Technical Manuals

Retrieve-by-text, answer-with-artefact: ask a question and get back the real figure image or the exact table rows, cited as `document › page › unit_id`.
Plan: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Data notes: [docs/data_inspection.md](docs/data_inspection.md).

Status: **Phases 0–4 complete**: setup, data model and store, Tier A index (12 figures + 15 tables), Layer A baseline (`eval/reports/20261126-154625_baseline.*`), and answering with the full API. The Next.js UI (Phase 5), PDF routing with the OCR gate (Phase 6) the failure-mode switches (Phase 7) and evaluation Layers B and C (Phase 8) are also built. Next: index data-7 and run Layer B (both need the call budget), then the docs skeletons (Phase 9).

## Terminal 1: vector DB (optional until indexing)

```powershell
docker compose up -d qdrant            # dashboard: http://localhost:6333/dashboard
```
No Docker? Set `VECTOR_BACKEND=memory` in `rag/.env`.

## Terminal 2: RAG service

Windows PowerShell:
```powershell
cd rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt        # OCR (a later phase) also needs the system tesseract binary
Copy-Item .env.example .env            # then set OPENROUTER_API_KEY in rag/.env
python scripts/check_models.py         # T1 readiness table: one tiny call per role (4 calls)
python scripts/download_data.py        # tiers A+B; add --tiers A,B,C for ViDoRe labels
python -m pytest                       # no network needed

python scripts/provenance_demo.py --backend memory   # broken units rejected and logged (no model calls)
python scripts/caption_sample.py --n 3               # try the caption prompt on 3 figures (≤3 calls, cached)
python scripts/build_index.py --corpus enginuity-t2 --dry-run   # estimate model calls
python scripts/build_index.py --corpus enginuity-t2 --reset     # ~12 caption + 2 embedding calls first time
python scripts/spot_check.py --n 5                   # 5 random units for the provenance spot-check
```
Retrieval and the Layer A baseline (record your E0.3 prediction first):
```powershell
python -m eval.gold                                   # data/qa.json: 60 questions, figure + table targets (no model calls)
python -m eval.run_eval --layers A --tag baseline     # ~4 embedding calls; T2 table + eval/reports/<time>_baseline.{json,md}
python -m eval.run_eval --compare eval/reports/<a>.json eval/reports/<b>.json   # question IDs that moved, by type
```
Answer quality (Layer B) and operations (Layer C):
```powershell
python -m eval.run_eval --layers A,B,C --sample 20 --seed 7 --tag dev-check   # ~45 calls: 20 answers + 20 judge + 5 live embed
python -m eval.run_eval --layers B,C --sample 20 --judge rubric --tag rubric  # key-fact rubric: no judge calls (~25)
python -m eval.run_eval --layers A,B,C --tag final --yes                      # all 60 questions: ~125 calls, needs --yes
```
- **Layer B (the T4 table):** answer correctness (LLM judge, or `--judge rubric`), citation accuracy, wrong-source rate, artefact correctness, abstain rate, and "correct but wrong source" (a right answer that cites the wrong unit).
  - The `.md` report lists 10 judgments with an empty "Human agrees?" column for your spot-check.
  - Judgments are cached, so re-grading the same answer is free. Generated answers are not cached.
  - The judge is `TEXT_MODEL` unless you set `JUDGE_MODEL`. If they are the same, the report notes that the generator grades its own table answers.
- **Layer C:** latency split into embedding, search and generation, plus calls per query, queries/minute under the cap, retries, ingestion time and index size.
  - Eval questions are embedded ahead of time, so the run adds 5 live embedding calls (`--live-embed N`) to time the real embedding API.
- **Budget guard:** Layer B prints its call estimate first and needs `--yes` above 20 questions. If 3 upstream failures happen in a row, the run stops and saves the partial results.

API (Terminal 2, from `rag/`):
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --port 8000
# in another PowerShell window:
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json -Depth 5
Invoke-RestMethod http://localhost:8000/examples
Invoke-RestMethod http://localhost:8000/query -Method Post -ContentType application/json `
  -Body '{"question": "Show the water pump assembly diagram"}' | ConvertTo-Json -Depth 6
Start-Process http://localhost:8000/artefact/data-2:p0138:figure:001   # opens the real figure image
```
Each answered question costs about 2 model calls (1 embedding, 1 answer). `/health` makes none unless you add `?deep=true` (4 calls).

## Terminal 3: UI (Next.js)

```powershell
cd web
npm install                          # first time only
Copy-Item .env.example .env.local    # NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
npm run dev                          # http://localhost:3000 (the API from Terminal 2 must be running)
```
If `node`/`npm` are "not recognized" right after installing Node.js, restart VS Code (or open a new terminal) so it picks up the new PATH. If PowerShell blocks `npm`, use `npm.cmd`.

PDF routing and the OCR gate (Tier B). Tesseract is found automatically in `C:\Program Files\Tesseract-OCR`, or set `TESSERACT_CMD`:
```powershell
python scripts/route_pages.py pdf:data-7            # pages per class, OCR gate, units per type, review queue (no model calls)
python scripts/build_index.py --corpus enginuity-t2 --corpus pdf:data-7 --dry-run   # ~70 calls: 58 captions + 12 embedding batches
python scripts/build_index.py --corpus enginuity-t2 --corpus pdf:data-7 --reset --yes
python scripts/build_index.py --corpus enginuity-t2 --corpus pdf:data-7:1-60 --reset  # a cheaper slice (~20 new calls)
```
OCR-failed pages go to `data/review_queue/<doc>_p<page>.json` (+ `.png`) and are never indexed. Per-page signals are saved in `data/routing/<doc>_pages.json`.

### Failure-mode experiments (Phase 7)

Change one switch, rebuild only if it is index-time, re-run Layer A with a new tag, then compare. Setting a switch with `$env:` affects only that PowerShell window; to keep it, put it in `rag/.env`.

| Switch | What changes | Rebuild? | Calls (Tier A) |
|---|---|---|---|
| `FIGURE_SEARCH_TEXT=title` | no-caption ablation: figure search text = manual title only | yes | ~1 embed |
| `FIGURE_SEARCH_TEXT=caption+title` | manual title prepended to the caption | yes | ~1 embed |
| `FIGURE_LINKED_TABLE_TERMS=true` | linked parts list's part numbers and names appended to figure text | yes | ~1 embed |
| `FIGURE_INDEX_MODE=image` | figure vectors from the image itself (only if `EMBED_MODEL` accepts images) | yes | ~1 embed |
| `HYBRID_BM25=true` (+ `BM25_WEIGHT`) | dense + BM25 keyword fusion at query time | no | 0 (question embeddings cached) |

```powershell
$env:HYBRID_BM25 = "true"                                       # query-time: no rebuild
python -m eval.run_eval --layers A --tag hybrid-bm25
python -m eval.run_eval --compare eval/reports/<baseline>.json eval/reports/<hybrid>.json
Remove-Item Env:HYBRID_BM25

$env:FIGURE_LINKED_TABLE_TERMS = "true"                         # index-time: rebuild first
python scripts/build_index.py --corpus enginuity-t2 --reset
python -m eval.run_eval --layers A --tag linked-terms
Remove-Item Env:FIGURE_LINKED_TABLE_TERMS
python scripts/build_index.py --corpus enginuity-t2 --reset     # back to the baseline index (0 calls, cached)
```
`--compare` first lists what changed between the two runs, and warns if more than one switch changed. The index variant and retrieval mode are saved in each report, and the API refuses to query an index built with a different variant than the config says. Restart the API after changing a switch.

### Text-type questions (ViDoRe, Tier C)

```powershell
python scripts/download_data.py --tiers C         # labels + 7 small PDFs (~14 MB)
python -m eval.gold                                # adds 74 English ViDoRe questions (page-level targets)
python scripts/build_index.py --corpus enginuity-t2 --corpus pdf:TO_00-25-172CL-1 --corpus pdf:TO_00-25-172CL-3 `
  --corpus pdf:TO_00-25-172CL-4 --corpus pdf:TO_00-25-172CL-5 --reset   # ~43 calls (28 captions + 15 embeddings)
python -m eval.run_eval --layers A --tag with-vidore                      # ~5 new question-embedding calls
```
- Enginuity is scored by unit; ViDoRe by **page+type** and **page**, and the report labels which mode each table uses.
- `eval/vidore_corpus_map.json` (committed) maps ViDoRe page ids to PDF pages. `scripts/map_vidore_pages.py` regenerates it.
- Questions on manuals that are not indexed are skipped and counted. `--source vidore` or `--source enginuity-t2` selects one set.
- If the index changes (more corpora), the Enginuity numbers are no longer comparable with the Tier A-only baseline. `--compare` shows the corpora change.

`scripts/map_enginuity_pages.py` regenerates `eval/enginuity_t2_pages.json` (the committed Task 2 → data-2.pdf page map). You only need it if the dataset changes.

macOS / Linux: the same, but use `source .venv/bin/activate`, `cp .env.example .env` and `bash scripts/download_data.sh`.

`check_models.py` exit codes: `0` all OK, `1` a check failed (the table says which, with a fix), `2` configuration error such as a missing key.

## Free-tier budget

Every `:free` model allows 20 requests/minute, and 50/day (under 10 credits bought) or 1,000/day (10+ credits). A full lab run needs about 200–300 calls. `check_models.py` prints today's remaining free requests. Captions and embeddings are cached under `rag/data/cache/`, so re-runs are free.
