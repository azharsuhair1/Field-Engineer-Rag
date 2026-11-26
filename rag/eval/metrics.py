"""Layer A metrics, per target type: recall@k, MRR@10, precision@k.

A per-question result looks like:
    {"id": "ent-q001", "targets": [{"type", "unit_id", "document_id", "page"}, ...],
     "ranked": [{"unit_id", "type", "document_id", "page", "score"}, ...]}   # rank order, mixed types

Match modes: "unit" (unit id equal: the default and the honest one), "page" (document + page),
"page+type" (document + page + unit type). The brief warns not to count page-only matches as unit hits,
so every report states its mode.
"""

from __future__ import annotations

TYPES = ("text", "figure", "table")
MATCH_MODES = ("unit", "page", "page+type")


def matches(hit: dict, target: dict, mode: str = "unit") -> bool:
    if mode == "unit":
        return hit.get("unit_id") == target["unit_id"]
    same_page = hit.get("document_id") == target["document_id"] and hit.get("page") == target["page"]
    if mode == "page":
        return same_page
    if mode == "page+type":
        return same_page and hit.get("type") == target["type"]
    raise ValueError(f"unknown match mode {mode!r}")


def relevant_flags(ranked: list[dict], targets: list[dict], mode: str = "unit") -> list[bool]:
    return [any(matches(h, t, mode) for t in targets) for h in ranked]


def first_rank(ranked: list[dict], targets: list[dict], mode: str = "unit", cutoff: int | None = None) -> int | None:
    for i, ok in enumerate(relevant_flags(ranked[:cutoff] if cutoff else ranked, targets, mode), start=1):
        if ok:
            return i
    return None


def _summarise(results: list[dict], targets_of, ks: tuple[int, ...], mode: str, mrr_cutoff: int) -> dict | None:
    rows = [(r, targets_of(r)) for r in results]
    rows = [(r, t) for r, t in rows if t]
    if not rows:
        return None
    n = len(rows)
    out: dict = {"n": n}
    ranks = [first_rank(r["ranked"], t, mode) for r, t in rows]
    for k in ks:
        out[f"recall@{k}"] = sum(1 for x in ranks if x is not None and x <= k) / n
    out[f"mrr@{mrr_cutoff}"] = sum(1 / x for x in ranks if x is not None and x <= mrr_cutoff) / n
    for k in ks:
        out[f"precision@{k}"] = sum(sum(relevant_flags(r["ranked"][:k], t, mode)) / k for r, t in rows) / n
    return out


def compute_layer_a(results: list[dict], ks: tuple[int, ...] = (1, 3, 5), mode: str = "unit",
                    mrr_cutoff: int = 10) -> dict:
    by_type = {}
    for utype in TYPES:
        by_type[utype] = _summarise(results, lambda r, u=utype: [t for t in r["targets"] if t["type"] == u],
                                    ks, mode, mrr_cutoff)
    return {"match_mode": mode, "ks": list(ks), "mrr_cutoff": mrr_cutoff, "by_type": by_type,
            "any": _summarise(results, lambda r: r["targets"], ks, mode, mrr_cutoff)}


def first_ranks_by_type(result: dict, mode: str = "unit", cutoff: int = 10) -> dict[str, int | None]:
    out = {}
    for utype in TYPES:
        targets = [t for t in result["targets"] if t["type"] == utype]
        if targets:
            out[utype] = first_rank(result["ranked"], targets, mode, cutoff)
    return out


# ---------------------------------------------------------------------------- Layer B

def ref_matches(ref: dict, target: dict, need_type: bool = False) -> bool:
    """Does a returned unit (citation or artefact) hit a gold target?

    Unit targets (Enginuity) match by unit id (plus type when `need_type`). Page targets (ViDoRe, no unit id)
    match by document + page, and by type when the target has one, so a page hit is never counted as a unit hit.
    """
    if not ref:
        return False
    if target.get("unit_id"):
        return ref.get("unit_id") == target["unit_id"] and (not need_type or ref.get("type") == target["type"])
    if target.get("type") is None:
        return not need_type and ref.get("document_id") == target["document_id"] and ref.get("page") == target["page"]
    return matches(ref, target, "page+type")


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def compute_layer_b(results: list[dict]) -> dict:
    """Answer quality from POST /query (generate=true) results.

    Per result: status, citation_unit_id, artefact {unit_id, type}, judgment {correct}, targets, error.
    - citation accuracy   = answered with the shown citation in the gold targets / answered
    - wrong-source rate   = answered with the shown citation NOT in the gold targets / answered
    - artefact correctness = artefact unit in the gold targets of the same type / answered
    - correct but wrong source = judged correct while citing a non-gold unit (the dangerous case)
    """
    ok = [r for r in results if not r.get("error")]
    answered = [r for r in ok if r["status"] == "answered"]

    def cited_ok(r: dict) -> bool:
        ref = r.get("citation") or {"unit_id": r.get("citation_unit_id")}
        return any(ref_matches(ref, t) for t in r["targets"])

    def artefact_ok(r: dict) -> bool:
        a = r.get("artefact") or {}
        return any(ref_matches(a, t, need_type=True) for t in r["targets"])

    def any_model_citation_ok(r: dict) -> bool:
        refs = r.get("model_cited_refs") or [{"unit_id": u} for u in r.get("model_cited") or []]
        return any(ref_matches(x, t) for x in refs if x for t in r["targets"])

    judged = [r for r in answered if (r.get("judgment") or {}).get("correct") is not None]
    correct = [r for r in judged if r["judgment"]["correct"]]
    by_type: dict = {}
    for utype in TYPES:
        rows = [r for r in answered if (r.get("artefact") or {}).get("type") == utype]
        if rows:
            by_type[utype] = {"answered": len(rows), "artefact_correct": _rate(sum(map(artefact_ok, rows)), len(rows)),
                              "citation_accuracy": _rate(sum(map(cited_ok, rows)), len(rows))}
    return {
        "n": len(results), "errors": len(results) - len(ok),
        "answered": len(answered), "abstained": sum(1 for r in ok if r["status"] == "abstained"),
        "abstain_rate": _rate(len(ok) - len(answered), len(ok)),
        "judged": len(judged), "ungraded": len(answered) - len(judged),
        "answer_correct_of_judged": _rate(len(correct), len(judged)),
        "answer_correct_of_all": _rate(len(correct), len(ok)),  # abstentions and ungraded count as not correct
        "citation_accuracy": _rate(sum(map(cited_ok, answered)), len(answered)),
        "wrong_source_rate": _rate(sum(1 for r in answered if not cited_ok(r)), len(answered)),
        "artefact_correctness": _rate(sum(map(artefact_ok, answered)), len(answered)),
        "any_model_citation_in_gold": _rate(sum(map(any_model_citation_ok, answered)), len(answered)),
        "correct_but_wrong_source": sum(1 for r in correct if not cited_ok(r)),
        "invalid_citations_stripped": sum(len(r.get("invalid_citations") or []) for r in answered),
        "uncited_answers": sum(1 for r in answered if r.get("uncited_answer")),
        "by_artefact_type": by_type,
    }


# ---------------------------------------------------------------------------- Layer C

def compute_layer_c(per_query: list[dict], index: dict, requests_per_minute: int, judge_calls: int = 0,
                    live_embed_ms: list[float] | None = None) -> dict:
    """Ops numbers. per_query: {timings_ms: {embed, search, generate, total}, model_calls, retries}.

    Eval queries hit the pre-warmed embedding cache, so their `embed` time is a cache read. `live_embed_ms`
    (real, uncached embedding calls) gives the honest retrieval latency: live embed + measured search.
    """
    rows = [q for q in per_query if q.get("timings_ms")]
    retrieval = [q["timings_ms"].get("embed", 0) + q["timings_ms"].get("search", 0) for q in rows]
    search = [q["timings_ms"].get("search", 0) for q in rows]
    live = live_embed_ms or []
    live_p50, live_p95 = percentile(live, 0.5), percentile(live, 0.95)
    search_p50, search_p95 = percentile(search, 0.5), percentile(search, 0.95)
    generation = [q["timings_ms"]["generate"] for q in rows if q["timings_ms"].get("generate")]
    total = [q["timings_ms"].get("total", 0) for q in rows]
    calls = [q.get("model_calls", 0) for q in rows]
    measured = sum(calls) / len(calls) if calls else None
    # Eval pre-warms question embeddings, so each query's own embedding call was a cache hit; a real user
    # question costs that 1 embedding call on top.
    cpq = measured + 1 if measured is not None else None
    ingest = (index.get("timings_s") or {})
    return {
        "calls_per_query_measured": measured,
        "n": len(rows),
        "latency_ms": {
            "retrieval_cached_p50": percentile(retrieval, 0.5), "retrieval_cached_p95": percentile(retrieval, 0.95),
            "embed_live_p50": live_p50, "embed_live_p95": live_p95, "embed_live_n": len(live),
            "search_p50": search_p50, "search_p95": search_p95,
            "retrieval_p50": (live_p50 + (search_p50 or 0)) if live else None,
            "retrieval_p95": (live_p95 + (search_p95 or 0)) if live else None,
            "generation_p50": percentile(generation, 0.5), "generation_p95": percentile(generation, 0.95),
            "total_p50": percentile(total, 0.5), "total_p95": percentile(total, 0.95),
        },
        "calls_per_query": cpq,
        "queries_per_minute_under_cap": (requests_per_minute / cpq) if cpq else None,
        "requests_per_minute_cap": requests_per_minute,
        "retries": sum(q.get("retries", 0) for q in rows),
        "judge_calls": judge_calls,  # evaluation overhead, not part of calls per query
        "ingestion_s": ingest.get("total"), "ingestion_breakdown_s": ingest or None,
        "index_size_bytes": index.get("index_size_bytes"),
        "units_by_type": index.get("units_by_type"),
        "index_build_calls": index.get("model_calls"),
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)
