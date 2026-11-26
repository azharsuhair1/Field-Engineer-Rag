"""One command for evaluation.

    python -m eval.run_eval --layers A --tag baseline                       # retrieval only (generator out of the loop)
    python -m eval.run_eval --layers A,B,C --sample 20 --seed 7 --tag dev-check
    python -m eval.run_eval --layers A,B,C --tag final --yes                # full run: needs --yes over 20 questions
    python -m eval.run_eval --layers B --judge rubric --sample 20           # key-fact rubric, no judge calls
    python -m eval.run_eval --layers A --api http://localhost:8000 --tag x  # against a running server
    python -m eval.run_eval --compare eval/reports/<a>.json eval/reports/<b>.json

Queries go through POST /query, the same endpoint the UI uses (generate=false for Layer A, true for Layer B):
in-process by default, or over HTTP with --api. Question embeddings are pre-warmed into the cache in batches.

Exit codes: 0 OK, 2 configuration/eval error, 3 call budget needs --yes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Callable

from app.config import RAG_DIR, Settings, get_settings
from app.errors import RagError
from app.openrouter import OpenRouterClient
from app.pipeline import read_report
from eval.gold import gold_path, load_gold, summary
from eval.judge import JUDGE_PROMPT_VERSION, make_judge
from eval.metrics import TYPES, compute_layer_a, compute_layer_b, compute_layer_c, first_ranks_by_type, percentile

REPORTS = RAG_DIR / "eval" / "reports"
EVAL_K = 10
LAYER_B_PROMPT_THRESHOLD = 20  # plan §10.3: print the estimate and require --yes above this many questions
DAILY_FREE_CAP_LOW = 50
MAX_CONSECUTIVE_UPSTREAM_ERRORS = 3
SPOT_CHECK_N = 10

QueryFn = Callable[[dict], tuple[int, dict]]


class EvalError(Exception):
    pass


def in_process_query_fn(settings: Settings) -> QueryFn:
    from fastapi.testclient import TestClient

    from app.server import create_app

    client = TestClient(create_app(settings))

    def call(body: dict) -> tuple[int, dict]:
        r = client.post("/query", json=body)
        return r.status_code, r.json()

    return call


def http_query_fn(base_url: str) -> QueryFn:
    import httpx

    def call(body: dict) -> tuple[int, dict]:
        r = httpx.post(f"{base_url.rstrip('/')}/query", json=body, timeout=180)
        return r.status_code, r.json()

    return call


def _ops(body: dict) -> dict:
    return {"timings_ms": body.get("timings_ms", {}), "model_calls": body.get("model_calls", 0),
            "retries": (body.get("meta") or {}).get("retries", 0)}


def _targets(g: dict) -> list[dict]:
    return [{k: t[k] for k in ("type", "unit_id", "document_id", "page")} for t in g["targets"]]


def _http_error(g: dict, status: int, body: dict) -> str:
    err = body.get("error", {})
    return (f"{g['id']}: HTTP {status} {err.get('code')}: {err.get('message')}"
            + (f"\n  Fix: {err['fix']}" if err.get("fix") else ""))


def primary_mode(g: dict) -> str:
    """Enginuity targets are units; ViDoRe targets are pages, so they are scored page+type (never as unit hits)."""
    return "page+type" if g.get("source") == "vidore" else "unit"


def indexed_documents(index: dict) -> set[str]:
    docs = set()
    for c in index.get("corpora") or []:
        if c == "enginuity-t2":
            docs.add("data-2")
        elif c.startswith("pdf:"):
            docs.add(c.split(":")[1])
    return docs


def filter_to_index(gold: list[dict], index: dict) -> tuple[list[dict], int]:
    """Keep questions whose target documents are all in the index (an unindexed manual is not a retrieval miss)."""
    docs = indexed_documents(index)
    kept = [g for g in gold if {t["document_id"] for t in g["targets"]} <= docs]
    return kept, len(gold) - len(kept)


# ---------------------------------------------------------------------------- Layer A

def run_layer_a(gold: list[dict], query: QueryFn, k: int = EVAL_K) -> tuple[list[dict], dict]:
    results, model_calls, retrieval_ms = [], 0, []
    for g in gold:
        status, body = query({"question": g["question"], "k": k, "type_filter": None, "generate": False})
        if status != 200:
            raise EvalError(_http_error(g, status, body))
        ranked = [{k2: s[k2] for k2 in ("unit_id", "type", "document_id", "page", "score")} for s in body["sources"]]
        r = {"id": g["id"], "source": g.get("source", "enginuity-t2"), "question": g["question"],
             "question_kind": g["question_kind"], "split": g["split"], "targets": _targets(g), "ranked": ranked,
             "match_mode": primary_mode(g), **_ops(body)}
        r["first_rank"] = first_ranks_by_type(r, mode=r["match_mode"], cutoff=k)
        results.append(r)
        model_calls += body.get("model_calls", 0)
        t = body.get("timings_ms", {})
        retrieval_ms.append(t.get("embed", 0) + t.get("search", 0))
    ops = {"query_model_calls": model_calls,
           "retrieval_ms_p50": percentile(retrieval_ms, 0.5), "retrieval_ms_p95": percentile(retrieval_ms, 0.95)}
    return results, ops


# ---------------------------------------------------------------------------- Layer B

def estimate_layer_b_calls(gold: list[dict], client: OpenRouterClient | None, settings: Settings, judge: str) -> dict:
    """Upper bound: 1 generation per question (abstentions before generation cost 0) + 1 judge call each
    (cached judgments cost 0, but answers are not known in advance) + uncached question-embedding batches."""
    n = len(gold)
    uncached = sum(1 for g in gold if client is None or not client.is_embedding_cached(g["question"], "query"))
    embed = -(-uncached // max(1, settings.embed_batch_size)) if uncached else 0
    judge_calls = n if judge == "llm" else 0
    return {"questions": n, "embed": embed, "generate": n, "judge": judge_calls, "total": embed + n + judge_calls}


def measure_live_embed_ms(client: OpenRouterClient, questions: list[str], n: int) -> list[float]:
    """Real query-embedding round trips (cache bypassed). Eval queries hit the pre-warmed cache, so without this
    the retrieval latency would leave out the embedding API entirely. Costs n calls."""
    out = []
    for q in questions[:n]:
        t = time.perf_counter()
        client.embed_texts([q], kind="query", use_cache=False)
        out.append((time.perf_counter() - t) * 1000)
    return out


def run_layer_b(gold: list[dict], query: QueryFn, judge, k: int | None = None) -> tuple[list[dict], dict]:
    results: list[dict] = []
    consecutive = 0
    stopped = None
    for g in gold:
        status, body = query({"question": g["question"], "k": k, "type_filter": None, "generate": True})
        base = {"id": g["id"], "source": g.get("source", "enginuity-t2"), "question": g["question"],
                "question_kind": g["question_kind"], "split": g["split"], "gold_answer": g["answer"],
                "targets": _targets(g)}
        if status == 502:  # one upstream failure should not throw away the calls already spent
            consecutive += 1
            results.append({**base, "error": body.get("error", {}).get("message", "upstream error")})
            if consecutive >= MAX_CONSECUTIVE_UPSTREAM_ERRORS:
                stopped = f"stopped after {consecutive} consecutive upstream errors (last: {results[-1]['error']})"
                break
            continue
        if status != 200:
            raise EvalError(_http_error(g, status, body))
        consecutive = 0
        meta = body.get("meta") or {}
        by_id = {s["unit_id"]: s for s in body["sources"]}

        def ref(unit_id: str | None) -> dict | None:
            s = by_id.get(unit_id)
            return {"unit_id": unit_id, "type": s["type"], "document_id": s["document_id"], "page": s["page"]} \
                if s else None

        citation_id = (body.get("citation") or {}).get("unit_id")
        r = {**base, "status": body["status"], "answer_type": body.get("answer_type"),
             "answer_text": body.get("answer_text"), "abstain_reason": body.get("abstain_reason"),
             "citation_unit_id": citation_id, "citation": ref(citation_id),
             "artefact": ref((body.get("artefact") or {}).get("unit_id")) if body.get("artefact") else None,
             "model_cited": [s["unit_id"] for s in body["sources"] if s.get("cited")],
             "model_cited_refs": [ref(s["unit_id"]) for s in body["sources"] if s.get("cited")],
             "invalid_citations": meta.get("invalid_citations"), "uncited_answer": meta.get("uncited_answer", False),
             "models_used": body.get("models_used"), **_ops(body)}
        if r["status"] == "answered" and r["answer_text"]:
            r["judgment"] = judge.judge(g, r["answer_text"]).to_dict()
        results.append(r)
    judge_calls = sum(1 for r in results if (r.get("judgment") or {}).get("model") and
                      not r["judgment"].get("cached"))
    return results, {"stopped_early": stopped, "judge_calls": judge_calls}


# ---------------------------------------------------------------------------- report formatting

def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def t2_table(metrics: dict, stage: str) -> str:
    lines = ["| Type | n | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stage |", "|---|---|---|---|---|---|---|"]
    for utype in TYPES:
        m = metrics["by_type"].get(utype)
        if m is None:
            lines.append(f"| {utype.capitalize()} | 0 | — | — | — | — | {stage} (no {utype} questions in gold set) |")
        else:
            lines.append(f"| {utype.capitalize()} | {m['n']} | {_fmt(m['recall@1'])} | {_fmt(m['recall@3'])} | "
                         f"{_fmt(m['recall@5'])} | {_fmt(m['mrr@10'])} | {stage} |")
    a = metrics["any"]
    if a:
        lines.append(f"| Any target | {a['n']} | {_fmt(a['recall@1'])} | {_fmt(a['recall@3'])} | "
                     f"{_fmt(a['recall@5'])} | {_fmt(a['mrr@10'])} | {stage} |")
    return "\n".join(lines)


def t4_table(b: dict, judge_desc: str) -> str:
    rows = [
        ("Answer correctness (of judged answers)", _fmt(b["answer_correct_of_judged"]), b["judged"], judge_desc),
        ("Answer correctness (of all questions)", _fmt(b["answer_correct_of_all"]), b["n"] - b["errors"],
         "abstained and ungraded count as not correct"),
        ("Citation accuracy", _fmt(b["citation_accuracy"]), b["answered"], "shown citation ∈ gold targets"),
        ("Wrong-source rate", _fmt(b["wrong_source_rate"]), b["answered"], "answered, citation ∉ gold"),
        ("Artefact correctness", _fmt(b["artefact_correctness"]), b["answered"],
         "artefact unit ∈ gold targets of the same type"),
        ("Abstain rate", _fmt(b["abstain_rate"]), b["n"] - b["errors"], "all gold questions are answerable"),
        ("Correct but wrong source", str(b["correct_but_wrong_source"]), b["judged"],
         "judged correct while citing a non-gold unit"),
        ("Faithfulness", "human check", 5, "five-answer UI check (E8.6), recorded in docs/report.md"),
    ]
    lines = ["| Metric | Value | n | Notes |", "|---|---|---|---|"]
    lines += [f"| {m} | {v} | {n} | {note} |" for m, v, n, note in rows]
    return "\n".join(lines)


def layer_c_table(c: dict) -> str:
    lat = c["latency_ms"]

    def ms(x):
        return "—" if x is None else f"{x:.0f}"

    size = c.get("index_size_bytes")
    rows = [
        ("Latency, retrieval (live embed + search) p50 / p95",
         f"{ms(lat['retrieval_p50'])} / {ms(lat['retrieval_p95'])} ms"
         + (f" (embed from {lat['embed_live_n']} live calls)" if lat["embed_live_n"] else " (not measured: --live-embed 0)")),
        ("Latency, embedding API (live) p50 / p95", f"{ms(lat['embed_live_p50'])} / {ms(lat['embed_live_p95'])} ms"),
        ("Latency, vector search p50 / p95", f"{ms(lat['search_p50'])} / {ms(lat['search_p95'])} ms"),
        ("Latency, retrieval with cached query embedding p50 / p95",
         f"{ms(lat['retrieval_cached_p50'])} / {ms(lat['retrieval_cached_p95'])} ms"),
        ("Latency, generation p50 / p95", f"{ms(lat['generation_p50'])} / {ms(lat['generation_p95'])} ms"),
        ("Latency, total per query as measured (cached embedding) p50 / p95",
         f"{ms(lat['total_p50'])} / {ms(lat['total_p95'])} ms"),
        ("Model calls per query (uncached question: +1 embedding)", _fmt(c["calls_per_query"])),
        ("Model calls per query as measured (question embedding cached)", _fmt(c["calls_per_query_measured"])),
        (f"Queries/minute under the {c['requests_per_minute_cap']} req/min cap",
         "—" if c["queries_per_minute_under_cap"] is None else f"{c['queries_per_minute_under_cap']:.1f}"),
        ("Retries (reported separately)", str(c["retries"])),
        ("Judge calls (evaluation overhead)", str(c["judge_calls"])),
        ("Ingestion time, last build", "—" if c["ingestion_s"] is None else f"{c['ingestion_s']:.1f} s"),
        ("Index size", "—" if size is None else f"{size / 1024:.0f} KiB"),
        ("Units by type", str(c["units_by_type"])),
        ("Index build model calls, last build", str(c["index_build_calls"])),
    ]
    return "\n".join(["| Measure | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])


def spot_check_rows(results: list[dict], n: int, seed: int) -> list[dict]:
    judged = [r for r in results if r.get("judgment")]
    return random.Random(seed).sample(judged, min(n, len(judged)))


def _cell(s: str | None, limit: int = 300) -> str:
    s = " ".join((s or "").split()).replace("|", "\\|")
    return s if len(s) <= limit else s[:limit] + "…"


def _config_snapshot(settings: Settings) -> dict:
    snap = settings.model_dump(exclude={"openrouter_api_key"})
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in snap.items()}


def write_report(report: dict, tag: str) -> tuple[Path, Path]:
    REPORTS.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}"
    jpath, mpath = REPORTS / f"{stem}.json", REPORTS / f"{stem}.md"
    jpath.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    layers = report.get("layers", ["A"])
    idx = report["index"]
    md = [f"# Evaluation report: {tag} (layers {', '.join(layers)})", "",
          f"- Created: {report['created_at']}  ",
          f"- Split: {report['split']} ({report['n_questions']} questions"
          + (f", random sample seed {report['seed']}" if report.get("sample") else "") + ")  ",
          f"- Index: {idx.get('embed_model')} / {idx.get('embed_dims')} dims / figure mode "
          f"{idx.get('figure_index_mode')}; units {idx.get('units_by_type')}; corpora {idx.get('corpora')}  ",
          f"- Variant: index {_fmt_variant(report['variant']['index'])}; "
          f"retrieval {_fmt_variant(report['variant']['retrieval'])}  ",
          f"- Model calls: {report['model_calls']}  "]
    m = report.get("metrics")
    if m or report.get("metrics_vidore"):
        md += [f"- Layer A: retrieval top-k = {report['k']}, mixed index, no type filter  ",
               f"- Retrieval latency p50/p95 (ms): {report['ops']['retrieval_ms_p50']} / "
               f"{report['ops']['retrieval_ms_p95']}"]
    if m:
        md += ["", f"## T2 (Enginuity, **{m['match_mode']}** match): retrieval by type", "", t2_table(m, tag), "",
               "Precision@k (by type): " + ", ".join(
                   f"{t} " + "/".join(_fmt(v[f'precision@{k}']) for k in m["ks"])
                   for t, v in m["by_type"].items() if v),
               "", "Notes (Enginuity, unit match): Tier A has no text-type questions. Each question has 1 figure "
               "and 1–2 table targets, so precision@k is capped well below 1 by construction. Ground-truth TSVs "
               "are LLM-extracted."]
    for mode, mv in (report.get("metrics_vidore") or {}).items():
        md += ["", f"## T2 (ViDoRe, **{mode}** match): retrieval by type", "", t2_table(mv, tag), "",
               "ViDoRe targets are pages, not units: a hit is a unit on a relevant page"
               + (" whose type matches the qrel content type." if mode == "page+type" else
                  ", of any type. This is looser than a unit hit and must not be reported as one.")]
    if report.get("skipped_not_indexed"):
        md += ["", f"Skipped {report['skipped_not_indexed']} gold question(s) whose manuals are not indexed."]
    b = report.get("metrics_b")
    if b:
        jd = report["judge"]
        judge_desc = (f"LLM judge {jd['model']} (prompt {jd['prompt_version']})" if jd["kind"] == "llm"
                      else "key-fact rubric (no model calls)")
        md += ["", "## T4: answer quality (Layer B)", "", t4_table(b, judge_desc), ""]
        if jd["kind"] == "llm" and jd.get("model") == report["config"].get("text_model"):
            md.append("Note: the judge model is the same as the text generation model (it grades its own answers "
                      "for table questions). Set JUDGE_MODEL to use a different one.")
        if b["errors"]:
            md.append(f"Errors: {b['errors']} question(s) failed upstream and are excluded.")
        if report.get("ops_b", {}).get("stopped_early"):
            md.append(f"**Partial run:** {report['ops_b']['stopped_early']}.")
        if b["by_artefact_type"]:
            md += ["", "By artefact type: " + "; ".join(
                f"{t}: {v['answered']} answered, artefact correct {_fmt(v['artefact_correct'])}, "
                f"citation accuracy {_fmt(v['citation_accuracy'])}" for t, v in b["by_artefact_type"].items())]
        rows = spot_check_rows(report["questions_b"], SPOT_CHECK_N, report["seed"])
        md += ["", f"### Judge spot-check ({len(rows)} judgments for the human to verify)", "",
               "| ID | Question | Gold answer | System answer | Cited | Judge | Reason | Human agrees? |",
               "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            j = r["judgment"]
            verdict = {True: "correct", False: "incorrect", None: "ungraded"}[j["correct"]]
            md.append(f"| {r['id']} | {_cell(r['question'], 160)} | {_cell(r['gold_answer'])} | "
                      f"{_cell(r['answer_text'])} | {r.get('citation_unit_id')} | {verdict} | "
                      f"{_cell(j['reason'], 160)} |  |")
    c = report.get("metrics_c")
    if c:
        md += ["", "## Layer C: operations", "", layer_c_table(c), "",
               f"Latency is from {c['n']} queries in this run"
               + (" (retrieval only: Layer B was not run)" if not b else "")
               + ". Eval queries read pre-warmed question embeddings from the cache, so the live embedding "
               "calls give the real retrieval latency. Ingestion time and calls are from the last index build"
               + (" — which was fully cached (0 model calls), so it is not a cold-build time"
                  if c.get("index_build_calls") and not any((c["index_build_calls"] or {}).values()) else "")
               + "."]
    md.append("")
    mpath.write_text("\n".join(md), encoding="utf-8")
    return jpath, mpath


def _fmt_variant(v: dict) -> str:
    return ", ".join(f"{k}={val}" for k, val in v.items() if val is not None) or "—"


def report_variant(settings: Settings, index: dict) -> dict:
    from app.retrieve import DEFAULT_VARIANT

    return {"index": {**DEFAULT_VARIANT, **(index.get("index_variant") or {})},
            "retrieval": settings.retrieval_variant()}


# ---------------------------------------------------------------------------- compare

_IGNORED_CONFIG = {"data_dir", "cors_origins", "openrouter_base_url", "tesseract_cmd", "qdrant_url"}


def config_diff(a: dict, b: dict) -> list[str]:
    """What changed between two runs: config switches, index variant, corpora and unit counts."""
    lines = []
    # A key missing from an older report had its default value (the switch did not exist yet).
    defaults = {k: f.default for k, f in Settings.model_fields.items()}
    keys = (set(ca := a.get("config", {})) | set(cb := b.get("config", {}))) - _IGNORED_CONFIG
    ca = {k: ca.get(k, defaults.get(k)) for k in keys}
    cb = {k: cb.get(k, defaults.get(k)) for k in keys}
    for key in sorted(keys):
        if ca.get(key) != cb.get(key):
            lines.append(f"  config {key}: {ca.get(key)!r} -> {cb.get(key)!r}")
    ia, ib = a.get("index", {}), b.get("index", {})
    for key in ("corpora", "units_by_type", "embed_dims", "caption_prompt_version"):
        if ia.get(key) != ib.get(key):
            lines.append(f"  index {key}: {ia.get(key)} -> {ib.get(key)}")
    if a.get("n_questions") != b.get("n_questions") or a.get("split") != b.get("split"):
        lines.append(f"  questions: {a.get('split')}/{a.get('n_questions')} -> {b.get('split')}/{b.get('n_questions')}")
    return lines


def _compare_layer_a(label: str, ma_all: dict | None, mb_all: dict | None, qa: list[dict], qb: list[dict]) -> list[str]:
    out = []
    for utype in TYPES:
        ma = ((ma_all or {}).get("by_type") or {}).get(utype)
        mb = ((mb_all or {}).get("by_type") or {}).get(utype)
        if not ma or not mb:
            continue
        deltas = ", ".join(f"{key} {ma[key]:.3f}->{mb[key]:.3f} ({mb[key] - ma[key]:+.3f})"
                           for key in ("recall@1", "recall@3", "recall@5", "mrr@10"))
        out.append(f"{label}{utype}: {deltas}")
        ra = {q["id"]: q["first_rank"].get(utype) for q in qa}
        rb = {q["id"]: q["first_rank"].get(utype) for q in qb}
        up, down = [], []
        for qid in sorted(set(ra) & set(rb)):
            x, y = ra[qid] or 99, rb[qid] or 99
            if y < x:
                up.append(f"{qid} ({ra[qid] or '-'}->{rb[qid] or '-'})")
            elif y > x:
                down.append(f"{qid} ({ra[qid] or '-'}->{rb[qid] or '-'})")
        out.append(f"  improved ({len(up)}): {', '.join(up) or 'none'}")
        out.append(f"  worsened ({len(down)}): {', '.join(down) or 'none'}")
    return out


def compare(a_path: Path, b_path: Path) -> str:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    out = [f"Compare {Path(a_path).name} -> {Path(b_path).name}", ""]
    diff = config_diff(a, b)
    out.append("What changed between the runs:" if diff else "What changed: nothing in config or index (re-run).")
    out += diff
    if len([d for d in diff if d.startswith("  config")]) > 1:
        out.append("  WARNING: more than one switch changed; the deltas below cannot be credited to one change.")
    out.append("")
    vid_a = ((a.get("metrics_vidore") or {}).get("page+type"))
    vid_b = ((b.get("metrics_vidore") or {}).get("page+type"))
    sections = [("", a.get("metrics"), b.get("metrics"), lambda q: q.get("source") != "vidore")]
    if vid_a and vid_b:
        sections.append(("ViDoRe page+type ", vid_a, vid_b, lambda q: q.get("source") == "vidore"))
    for label, xa, xb, keep in sections:
        out += _compare_layer_a(label, xa, xb, [q for q in a.get("questions", []) if keep(q)],
                                [q for q in b.get("questions", []) if keep(q)])
    ba, bb = a.get("metrics_b"), b.get("metrics_b")
    if ba and bb:
        out.append("Layer B:")
        for key in ("answer_correct_of_judged", "citation_accuracy", "wrong_source_rate", "artefact_correctness",
                    "abstain_rate"):
            x, y = ba.get(key), bb.get(key)
            if x is not None and y is not None:
                out.append(f"  {key}: {x:.3f}->{y:.3f} ({y - x:+.3f})")
        out.append(f"  correct_but_wrong_source: {ba['correct_but_wrong_source']}->{bb['correct_but_wrong_source']}")
    return "\n".join(out)


# ---------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation layers and save a report")
    parser.add_argument("--layers", default="A", help="comma-separated: A (retrieval), B (answers), C (ops)")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--sample", type=int, help="random sample of N questions")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--source", choices=["all", "enginuity-t2", "vidore"], default="all",
                        help="gold source; questions on manuals not in the index are skipped either way")
    parser.add_argument("--judge", choices=["llm", "rubric"], default="llm", help="Layer B answer grader")
    parser.add_argument("--yes", action="store_true",
                        help=f"allow Layer B on more than {LAYER_B_PROMPT_THRESHOLD} questions")
    parser.add_argument("--live-embed", type=int, default=5, metavar="N",
                        help="Layer C: N uncached query-embedding calls to measure real embedding latency (0 = off)")
    parser.add_argument("--api", help="base URL of a running server; default calls the endpoint in-process")
    parser.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    args = parser.parse_args(argv)

    if args.compare:
        print(compare(*args.compare))
        return 0
    layers = {x.strip().upper() for x in args.layers.split(",") if x.strip()}
    if not layers or layers - {"A", "B", "C"}:
        print("--layers takes A, B and/or C, e.g. --layers A,B,C", file=sys.stderr)
        return 2

    settings = get_settings()
    try:
        gold = load_gold()
    except FileNotFoundError as e:
        print(f"{e}", file=sys.stderr)
        return 2
    if args.source != "all":
        gold = [g for g in gold if g.get("source", "enginuity-t2") == args.source]
    gold, skipped = filter_to_index(gold, read_report(settings) or {})
    if skipped:
        print(f"Skipping {skipped} question(s) whose manuals are not in the index "
              f"(indexed: {sorted(indexed_documents(read_report(settings) or {}))}).")
    if not gold:
        print("No gold questions match the indexed manuals.", file=sys.stderr)
        return 2
    if args.split != "all":
        gold = [g for g in gold if g["split"] == args.split]
    if args.sample:
        gold = random.Random(args.seed).sample(gold, min(args.sample, len(gold)))

    try:
        warm = OpenRouterClient(settings)
        if "B" in layers:
            est = estimate_layer_b_calls(gold, warm, settings, args.judge)
            print(f"Layer B estimate (upper bound): {est['questions']} questions -> {est['generate']} generation + "
                  f"{est['judge']} judge + {est['embed']} embedding = {est['total']} calls"
                  + (f" (+ {min(args.live_embed, len(gold))} live-embed for Layer C)."
                     if "C" in layers and args.live_embed > 0 else "."))
            if est["total"] > DAILY_FREE_CAP_LOW:
                print(f"  Note: over {DAILY_FREE_CAP_LOW} calls; free accounts with under 10 credits are capped at "
                      f"{DAILY_FREE_CAP_LOW}/day (scripts/check_models.py shows what is left today).")
            if len(gold) > LAYER_B_PROMPT_THRESHOLD and not args.yes:
                print(f"Layer B on more than {LAYER_B_PROMPT_THRESHOLD} questions needs --yes "
                      f"(or use --sample {LAYER_B_PROMPT_THRESHOLD}).", file=sys.stderr)
                return 3
        warm.embed_texts([g["question"] for g in gold], kind="query")  # batched; the API then hits the cache
        prewarm_calls = warm.stats()["total_calls"]
        query = http_query_fn(args.api) if args.api else in_process_query_fn(settings)
        if args.api and "B" in layers and args.judge == "llm":
            print("  Note: with --api the server and the judge rate-limit separately; "
                  "lower REQUESTS_PER_MINUTE if you hit 429s.")
        results_a, ops = (run_layer_a(gold, query) if ("A" in layers or layers == {"C"}) else ([], {}))
        results_b, ops_b = [], {}
        if "B" in layers:
            judge = make_judge(args.judge, settings, warm)
            results_b, ops_b = run_layer_b(gold, query, judge)
        live_embed = []
        if "C" in layers and args.live_embed > 0:
            n_live = min(args.live_embed, len(gold))
            print(f"Layer C: measuring live embedding latency with {n_live} uncached calls (--live-embed 0 to skip).")
            live_embed = measure_live_embed_ms(warm, [g["question"] for g in gold], n_live)
    except RagError as e:
        print(f"{e.code.upper()}: {e.message}" + (f"\n  Fix: {e.fix}" if e.fix else ""), file=sys.stderr)
        return 2
    except EvalError as e:
        print(f"EVAL ERROR: {e}", file=sys.stderr)
        return 2

    index = read_report(settings) or {}
    report: dict = {
        "tag": args.tag, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "layers": sorted(layers),
        "split": args.split, "sample": args.sample, "seed": args.seed, "n_questions": len(gold), "k": EVAL_K,
        "endpoint": args.api or "in-process POST /query",
        "config": _config_snapshot(settings), "index": index, "variant": report_variant(settings, index),
        "gold": {"path": str(gold_path()), **summary(gold)},
        "model_calls": {"prewarm_embed": prewarm_calls, "queries_layer_a": ops.get("query_model_calls", 0)},
        "ops": ops,
    }
    report["source"] = args.source
    report["skipped_not_indexed"] = skipped
    if results_a and "A" in layers:
        ent = [r for r in results_a if r["source"] != "vidore"]
        vid = [r for r in results_a if r["source"] == "vidore"]
        report["metrics"] = compute_layer_a(ent) if ent else None  # unit mode (Enginuity)
        if vid:
            report["metrics_vidore"] = {mode: compute_layer_a(vid, mode=mode) for mode in ("page+type", "page")}
        report["questions"] = results_a
    if "B" in layers:
        report["metrics_b"] = compute_layer_b(results_b)
        sources = sorted({r["source"] for r in results_b})
        if len(sources) > 1:
            report["metrics_b_by_source"] = {s: compute_layer_b([r for r in results_b if r["source"] == s])
                                             for s in sources}
        report["questions_b"] = results_b
        report["ops_b"] = ops_b
        report["judge"] = {"kind": args.judge, "model": settings.model_for_role("judge") if args.judge == "llm"
                           else None, "prompt_version": JUDGE_PROMPT_VERSION if args.judge == "llm" else None}
        report["model_calls"]["queries_layer_b"] = sum(r.get("model_calls", 0) for r in results_b)
        report["model_calls"]["judge"] = ops_b.get("judge_calls", 0)
    if "C" in layers:
        per_query = results_b if results_b else results_a
        report["metrics_c"] = compute_layer_c([r for r in per_query if not r.get("error")], index,
                                              settings.requests_per_minute, ops_b.get("judge_calls", 0),
                                              live_embed_ms=live_embed)
        report["model_calls"]["live_embed"] = len(live_embed)
    jpath, mpath = write_report(report, args.tag)

    if report.get("metrics"):
        print("Enginuity (unit match):\n" + t2_table(report["metrics"], args.tag))
    for mode, mv in (report.get("metrics_vidore") or {}).items():
        print(f"\nViDoRe ({mode} match; page-level targets, not unit hits):\n" + t2_table(mv, args.tag))
    if report.get("metrics_b"):
        print("\n" + t4_table(report["metrics_b"], args.judge))
        if ops_b.get("stopped_early"):
            print(f"\nPARTIAL RUN: {ops_b['stopped_early']}")
    if report.get("metrics_c"):
        print("\n" + layer_c_table(report["metrics_c"]))
    print(f"\nModel calls: {report['model_calls']}")
    print(f"Saved {jpath}\n      {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
