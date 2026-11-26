"""FastAPI service. The UI and the evaluator both call these endpoints.

    uvicorn app.server:app --port 8000

POST /query            answer (generate=true) or retrieval only (generate=false)
GET  /health           cached readiness + live state; ?deep=true makes one tiny call per model role
GET  /examples         example questions, one per type where available
GET  /artefact/{id}    the real figure image, table rows (JSON) or text span
"""

from __future__ import annotations

import json
import re
import time
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import Settings, get_settings
from .diagnostics import ROLES, check_api_key, run_readiness, save_results
from .errors import ConfigError, RagError, UpstreamModelError
from .generate import Answerer
from .pipeline import read_report
from .retrieve import Retriever, check_index_matches
from .schemas import QueryRequest, QueryResponse, source_item
from .store import make_store

OUT_OF_SCOPE_EXAMPLE = "What is the torque for the main rotor hub retaining bolts?"
_MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def _error(code: str, message: str, status: int, **extra: str | None) -> JSONResponse:
    err = {"code": code, "message": message, **{k: v for k, v in extra.items() if v}}
    return JSONResponse({"error": err}, status_code=status)


def create_app(settings: Settings | None = None,
               retriever_factory: Callable[[Settings], Retriever] | None = None) -> FastAPI:
    settings = settings or get_settings()
    factory = retriever_factory or (lambda s: Retriever(s))
    app = FastAPI(title="Manual RAG", version="0.4")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["*"],
                       allow_headers=["*"])
    state: dict = {"model_errors": {}, "examples": None}

    def retriever() -> Retriever:
        # Built lazily, so the service starts (and reports config errors as JSON) even without a key.
        if "retriever" not in state:
            state["retriever"] = factory(settings)
        return state["retriever"]

    def current_store():
        try:
            return retriever().current_store()
        except ConfigError as e:
            if "OPENROUTER_API_KEY" not in e.message:
                raise
            return make_store(settings)  # no key: still let /health and /artefact read the index

    # ------------------------------------------------------------------ errors

    @app.exception_handler(RagError)
    async def _rag_error(_: Request, e: RagError) -> JSONResponse:
        if isinstance(e, UpstreamModelError) and e.role:
            state["model_errors"][e.role] = {"model": e.model, "message": e.message, "fix": e.fix,
                                             "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        return JSONResponse(e.to_dict(), status_code=e.http_status)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, e: RequestValidationError) -> JSONResponse:
        first = e.errors()[0] if e.errors() else {}
        where = ".".join(str(x) for x in first.get("loc", []) if x not in ("body", "query", "path"))
        return _error("bad_request", f"{where}: {first.get('msg', 'invalid request')}".strip(": "), 400)

    # ------------------------------------------------------------------ query

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        if req.generate:
            resp = Answerer(settings, retriever()).answer(req.question, req.k, req.type_filter)
            state["model_errors"].pop("embed", None)
            gen = resp.models_used.get("generate")
            if gen:
                state["model_errors"].pop("figure" if resp.answer_type == "figure" and gen == settings.figure_model
                                          else "text", None)
            return resp
        t0 = time.perf_counter()
        r = retriever().retrieve(req.question, req.k, req.type_filter)
        state["model_errors"].pop("embed", None)
        return QueryResponse(
            status="retrieved",
            sources=[source_item(h) for h in r.hits],
            timings_ms={**r.timings_ms, "generate": 0, "total": round((time.perf_counter() - t0) * 1000)},
            model_calls=r.model_calls,
            models_used={"embed": settings.embed_model},
            meta={"retrieval_mode": r.mode, "retries": r.retries},
        )

    # ------------------------------------------------------------------ health

    def _cached_model_checks() -> list[dict]:
        path = settings.data_dir / "diagnostics.json"
        cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"checks": []}
        by_name = {c["name"]: c for c in cached["checks"]}
        out = []
        for role in ROLES:
            want = settings.model_for_role(role)
            c = by_name.get(f"model:{role}")
            if c is None:
                check = {"name": f"model:{role}", "ok": False, "detail": f"{want}: not checked yet",
                         "fix": "Run python scripts/check_models.py or GET /health?deep=true."}
            elif c.get("model") != want:
                check = {"name": f"model:{role}", "ok": False,
                         "detail": f"slug changed to {want} since the last check ({c.get('model')})",
                         "fix": "Run GET /health?deep=true or scripts/check_models.py to verify the new slug."}
            else:
                check = {"name": f"model:{role}", "ok": c["ok"],
                         "detail": f"{want} {c.get('ms')} ms (checked {cached.get('checked_at')})" if c["ok"]
                         else c.get("detail", ""), "fix": c.get("fix")}
            err = state["model_errors"].get(role)
            if err and err["model"] == want:
                check = {"name": f"model:{role}", "ok": False, "detail": f"last call failed: {err['message']}",
                         "fix": err["fix"]}
            out.append(check)
        return out

    @app.get("/health")
    def health(deep: bool = False) -> dict:
        key = check_api_key(settings)
        checks = [{"name": "api_key", "ok": key.ok, "detail": "" if key.ok else key.detail, "fix": key.fix}]
        report = read_report(settings)
        try:
            store = current_store()
            checks.append({"name": "vector_db", "ok": True, "detail": store.describe()})
        except RagError as e:
            checks.append({"name": "vector_db", "ok": False, "detail": e.message, "fix": e.fix})
        try:
            check_index_matches(settings, report)
            checks.append({"name": "index_model_match", "ok": True, "detail": ""})
        except RagError as e:
            checks.append({"name": "index_model_match", "ok": False, "detail": e.message, "fix": e.fix})
        if deep and key.ok:
            results = run_readiness(settings, include_db=False, client_factory=lambda s: retriever().client)
            save_results(settings, results)
            for r in results:
                if r.name.startswith("model:") and r.ok:
                    state["model_errors"].pop(r.name.split(":", 1)[1], None)
        checks += _cached_model_checks()
        return {
            "status": "ok" if all(c["ok"] for c in checks) else "degraded",
            "checks": checks,
            "index": {"built_at": (report or {}).get("built_at"),
                      "units_by_type": (report or {}).get("units_by_type", {})},
        }

    # ------------------------------------------------------------------ examples

    @app.get("/examples")
    def examples() -> list[dict]:
        if state["examples"] is None:
            out: list[dict] = []
            try:
                store = current_store()
                units = [u for u in (store.get(i) for i in sorted(store.list_ids())) if u]
            except RagError:
                units = []
            figures = sorted((u for u in units if u.type == "figure" and u.meta.get("manual_title")),
                             key=lambda u: u.provenance.page or 0)
            for u in figures[:: max(1, len(figures) // 2)][:2]:
                name = re.sub(r"^Figure\s+\S+\.\s*", "", u.meta["manual_title"])
                name = re.sub(r"\s*\(Sheet.*?\)", "", name).strip()
                out.append({"question": f"Show the {name.lower()} diagram", "type": "figure"})
            gold_path = settings.data_dir / "qa.json"
            gold = json.loads(gold_path.read_text(encoding="utf-8")) if gold_path.exists() else []
            table_qs = [{"question": g["question"], "type": "table"}
                        for g in gold if g["question_kind"] == "part_number"][:2]
            if not table_qs:
                tables = [u for u in units if u.type == "table" and u.table and u.table.rows]
                if tables:
                    t = tables[0].table
                    cols = [c.lower() for c in t.columns]
                    desc = t.rows[0][cols.index("description")] if "description" in cols else t.rows[0][-1]
                    where = f" in the {t.caption.lower()}" if t.caption else ""
                    table_qs = [{"question": f"What is the part number for {desc}{where}?", "type": "table"}]
            out += table_qs
            texts = [u for u in units if u.type == "text"]
            if texts:
                out.append({"question": " ".join(texts[0].search_text.split()[:12]) + "?", "type": "text"})
            out.append({"question": OUT_OF_SCOPE_EXAMPLE, "type": "out_of_scope"})
            state["examples"] = out
        return state["examples"]

    # ------------------------------------------------------------------ artefacts

    @app.get("/artefact/{unit_id}", response_model=None)
    def artefact(unit_id: str) -> FileResponse | JSONResponse:
        unit = current_store().get(unit_id)
        if unit is None:
            return _error("not_found", f"no unit {unit_id!r} in the index", 404)
        if not unit.artefact_path:
            return _error("not_found", f"unit {unit_id!r} has no artefact", 404)
        base = (settings.data_dir / "artefacts").resolve()
        path = (settings.data_dir / unit.artefact_path).resolve()
        if not path.is_relative_to(base):
            return _error("forbidden", "artefact path resolves outside DATA_DIR/artefacts", 403)
        if not path.is_file():
            return _error("not_found", f"artefact file for {unit_id!r} is missing on disk", 404,
                          fix="Rebuild with python scripts/build_index.py --reset.")
        if unit.type == "figure":
            return FileResponse(path, media_type=_MEDIA.get(path.suffix.lower(), "application/octet-stream"))
        data = json.loads(path.read_text(encoding="utf-8"))
        if unit.type == "table":
            return JSONResponse(data)
        return JSONResponse({"text": data.get("text", unit.text) if isinstance(data, dict) else unit.text})

    return app


app = create_app()
