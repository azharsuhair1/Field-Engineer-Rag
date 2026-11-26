"""Answering (F1 fail-closed, citations, artefact choice) and the full API, all with fakes."""

import json

import pytest
from fastapi.testclient import TestClient

from app.generate import Answerer, clean_citations
from app.ingest import EnginuityTask2Loader
from app.openrouter import OpenRouterClient, RateLimiter
from app.pipeline import build_index
from app.retrieve import Retrieval, Retriever
from app.schemas import Hit, Provenance, TableData, Unit
from app.server import create_app
from app.store import MemoryStore, index_meta_from_settings
from tests.conftest import chat_response, status_error
from tests.fixtures_t2 import LONG_CAPTION, make_t2_corpus


# ---------------------------------------------------------------- a fake retriever for the answer logic

def _unit(utype, page=10, uid=None, doc="data-2", **kw):
    uid = uid if uid is not None else f"{doc}:p{page:04d}:{utype}:001" if page else "x:nopage"
    return Unit(type=utype, search_text=f"{utype} search text", provenance=Provenance(
        document_id=doc, page=page, unit_id=uid), **kw)


class FakeRetriever:
    def __init__(self, client, hits):
        self.client = client
        self._hits = hits

    def retrieve(self, question, k=None, type_filter=None):
        return Retrieval(hits=self._hits, timings_ms={"embed": 1, "search": 1}, model_calls=0)


def _answerer(settings, client, units, scores=None):
    scores = scores or [0.9 - 0.1 * i for i in range(len(units))]
    hits = [Hit(unit=u, score=s, rank=i + 1) for i, (u, s) in enumerate(zip(units, scores))]
    return Answerer(settings, FakeRetriever(client, hits))


def test_answer_abstains_when_no_hits(settings, client, fake_sdk):
    resp = _answerer(settings, client, []).answer("q")
    assert resp.status == "abstained" and resp.abstain_reason == "nothing relevant was retrieved"
    assert resp.citation is None and fake_sdk.count("chat") == 0


def test_answer_abstains_when_only_unsourced_hits(settings, client, fake_sdk):
    unsourced = [_unit("figure", page=None, uid="data-2:p????:figure:001"), _unit("table", page=None, uid="t")]
    resp = _answerer(settings, client, unsourced).answer("q")
    assert resp.status == "abstained" and resp.abstain_reason == "no retrieved unit has a resolvable page"
    assert resp.citation is None and resp.artefact is None
    assert len(resp.sources) == 2 and not any(s.sourced for s in resp.sources)
    assert fake_sdk.count("chat") == 0  # never asks a model to answer from unsourced material


def test_unsourced_top_hit_is_skipped(settings, client, fake_sdk):
    fake_sdk.chat_reply = "Use 4 washers [data-2:p0029:table:001]."
    units = [_unit("figure", page=None, uid="nopage-fig"),
             _unit("table", 29, table=TableData(columns=["a"], rows=[["1"]]))]
    resp = _answerer(settings, client, units).answer("q")
    assert resp.status == "answered" and resp.answer_type == "table"
    assert resp.citation.unit_id == "data-2:p0029:table:001"
    assert [s.sourced for s in resp.sources] == [False, True]


@pytest.mark.parametrize("utype,model_role", [("table", "text"), ("text", "text")])
def test_answer_type_follows_top_sourced_hit(settings, client, fake_sdk, utype, model_role):
    extra = {"table": TableData(columns=["item_no", "part_no"], rows=[["7", "MS35338-48"]])} if utype == "table" \
        else {"text": "Torque the bolts to 25 lb-ft."}
    top = _unit(utype, 29, **extra)
    fake_sdk.chat_reply = f"Answer [{top.unit_id}]."
    resp = _answerer(settings, client, [top, _unit("figure", 28)]).answer("q")
    assert resp.status == "answered" and resp.answer_type == utype
    assert resp.artefact.unit_id == top.unit_id and resp.artefact.url == f"/artefact/{top.unit_id}"
    if utype == "table":
        assert resp.artefact.table.rows == [["7", "MS35338-48"]]  # the exact rows, not a paraphrase
    else:
        assert resp.artefact.text == "Torque the bolts to 25 lb-ft."
    sent = fake_sdk.calls[-1][1]
    assert sent["model"] == settings.text_model and sent["messages"][0]["role"] == "system"
    assert resp.models_used["generate"] == settings.text_model


def test_figure_answer_sends_the_image_to_the_figure_model(settings, client, fake_sdk, tmp_path):
    from PIL import Image
    img = settings.data_dir / "artefacts" / "figures" / "f.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (50, 50), "white").save(img)
    top = _unit("figure", 28, artefact_path="artefacts/figures/f.png")
    fake_sdk.chat_reply = f"It is the water pump [{top.unit_id}]."
    resp = _answerer(settings, client, [top, _unit("table", 29)]).answer("show the water pump")
    assert resp.answer_type == "figure" and resp.citation.label == "data-2 › p.28 › data-2:p0028:figure:001"
    sent = fake_sdk.calls[-1][1]
    assert sent["model"] == settings.figure_model
    assert sent["messages"][-1]["content"][1]["type"] == "image_url"
    assert resp.sources[0].cited


def test_invalid_model_citations_are_stripped(settings, client, fake_sdk):
    top = _unit("table", 29, table=TableData(columns=["a"], rows=[["1"]]))
    fake_sdk.chat_reply = (f"Order them separately [{top.unit_id}, data-9:p0001:table:001]. "
                           "See also [made-up:p0099:figure:003].")
    resp = _answerer(settings, client, [top]).answer("q")
    assert resp.answer_text == f"Order them separately [{top.unit_id}]. See also."
    assert resp.meta["invalid_citations"] == ["data-9:p0001:table:001", "made-up:p0099:figure:003"]


def test_insufficient_sources_abstains_but_keeps_artefact(settings, client, fake_sdk):
    fake_sdk.chat_reply = "INSUFFICIENT_SOURCES"
    top = _unit("table", 29, table=TableData(columns=["a"], rows=[["1"]]))
    resp = _answerer(settings, client, [top]).answer("q")
    assert resp.status == "abstained" and "do not contain" in resp.abstain_reason
    assert resp.artefact.unit_id == top.unit_id and resp.citation is None and len(resp.sources) == 1


def test_min_score_floor_abstains(settings, client, fake_sdk):
    s = settings.model_copy(update={"min_score": 0.5})
    resp = _answerer(s, client, [_unit("table", 29)], scores=[0.31]).answer("q")
    assert resp.status == "abstained" and "0.31" in resp.abstain_reason and fake_sdk.count("chat") == 0


def test_clean_citations_leaves_non_citation_brackets():
    text, valid, invalid = clean_citations("Use a [1/2 in] socket [a:p1:t:1].", {"a:p1:t:1"})
    assert text == "Use a [1/2 in] socket [a:p1:t:1]." and valid == ["a:p1:t:1"] and invalid == []


# ---------------------------------------------------------------- full API over a real (mini) index

@pytest.fixture
def api(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    map_path = make_t2_corpus(settings.data_dir)
    client = OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None),
                              sleep=lambda s: None)
    store = MemoryStore(settings.data_dir / "index", index_meta=index_meta_from_settings(settings))
    build_index(settings, ["enginuity-t2"], reset=True, client=client, store=store,
                ingested=[EnginuityTask2Loader(settings, mapping_path=map_path).load()])
    retriever = Retriever(settings, client=client, store=store)
    return TestClient(create_app(settings, retriever_factory=lambda s: retriever)), store, fake_sdk


def test_query_answers_with_citation_and_sources(api):
    app, _, fake = api
    fake.chat_reply = "See the parts list [data-2:p0029:table:001]."
    body = app.post("/query", json={"question": "cylinder block liner part number"}).json()
    assert body["status"] in ("answered", "abstained")
    assert body["sources"] and all(s["label"].startswith("data-2 › p.") for s in body["sources"])
    if body["status"] == "answered":
        assert body["citation"]["label"].startswith("data-2 › p.")
        assert body["artefact"]["url"].startswith("/artefact/data-2:")
    assert set(body["timings_ms"]) == {"embed", "search", "generate", "total"}


def test_artefact_serves_figure_and_table(api):
    app, _, _ = api
    r = app.get("/artefact/data-2:p0028:figure:001")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    t = app.get("/artefact/data-2:p0029:table:001").json()
    assert t["columns"][0] == "item_no" and t["rows"][0][1] == "8923317"
    assert app.get("/artefact/nope:p0001:figure:001").status_code == 404


def test_artefact_path_traversal_blocked(api, settings):
    app, store, _ = api
    secret = settings.data_dir / "secret.txt"
    secret.write_text("do not serve", encoding="utf-8")
    evil = Unit(type="figure", search_text="evil", artefact_path="artefacts/../secret.txt",
                provenance=Provenance(document_id="data-2", page=5, unit_id="data-2:p0005:figure:009"))
    store.upsert([evil], [[0.5, 0.5, 0.5, 0.5]])
    r = app.get("/artefact/data-2:p0005:figure:009")
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"
    assert "do not serve" not in r.text


def test_broken_slug_gives_upstream_error_naming_model(api):
    app, _, fake = api
    fake.queues["chat"].append(status_error(404, "No endpoints found for vendor/vision-a:free"))
    fake.queues["chat"].append(status_error(404, "No endpoints found for vendor/text:free"))
    r = app.post("/query", json={"question": "show the cylinder block"})
    assert r.status_code == 502
    err = r.json()["error"]
    assert err["code"] == "upstream_model_error" and err["model"] in ("vendor/vision-a:free", "vendor/text:free")
    assert "_MODEL" in err["fix"]
    health = app.get("/health").json()
    assert health["status"] == "degraded"
    assert any(not c["ok"] and "last call failed" in c["detail"] for c in health["checks"])


def test_health_reports_checks_without_model_calls(api, settings):
    app, _, fake = api
    (settings.data_dir / "diagnostics.json").write_text(json.dumps({"checked_at": "t", "checks": [
        {"name": f"model:{r}", "ok": True, "model": settings.model_for_role(r), "ms": 5, "detail": "ok"}
        for r in ("embed", "vision", "text", "figure")]}), encoding="utf-8")
    n = len(fake.calls)
    body = app.get("/health").json()
    assert len(fake.calls) == n
    assert body["status"] == "ok", body
    assert [c["name"] for c in body["checks"]][:3] == ["api_key", "vector_db", "index_model_match"]
    assert body["index"]["units_by_type"]["figure"] == 2


def test_health_flags_changed_slug(api, settings):
    app, _, _ = api
    (settings.data_dir / "diagnostics.json").write_text(json.dumps({"checked_at": "t", "checks": [
        {"name": "model:text", "ok": True, "model": "vendor/old-text:free", "ms": 5, "detail": "ok"}]}),
        encoding="utf-8")
    body = app.get("/health").json()
    text = next(c for c in body["checks"] if c["name"] == "model:text")
    assert body["status"] == "degraded" and not text["ok"] and "slug changed" in text["detail"]


def test_examples_cover_types(api, settings):
    app, _, _ = api
    ex = app.get("/examples").json()
    types = [e["type"] for e in ex]
    assert len(ex) >= 3 and {"figure", "table", "out_of_scope"} <= set(types)
    assert ex[0]["question"].startswith("Show the ")
    assert "repair parts list, figure" in next(e for e in ex if e["type"] == "table")["question"]
