import json

import pytest
from fastapi.testclient import TestClient

from app.errors import IndexModelMismatch
from app.ingest import EnginuityTask2Loader
from app.openrouter import OpenRouterClient, RateLimiter
from app.pipeline import build_index
from app.retrieve import Retriever, check_index_matches
from app.server import create_app
from app.store import MemoryStore, index_meta_from_settings
from eval.gold import build_gold, clean_context, question_kind
from eval.metrics import compute_layer_a, first_rank
from eval.run_eval import compare, run_layer_a
from tests.fixtures_t2 import LONG_CAPTION, make_t2_corpus


@pytest.fixture
def indexed(settings, fake_sdk):
    """A built memory index over the mini corpus, plus a retriever sharing the fake client."""
    fake_sdk.chat_reply = LONG_CAPTION
    map_path = make_t2_corpus(settings.data_dir)
    client = OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None),
                              sleep=lambda s: None)
    store = MemoryStore(settings.data_dir / "index", index_meta=index_meta_from_settings(settings))
    build_index(settings, ["enginuity-t2"], reset=True, client=client, store=store,
                ingested=[EnginuityTask2Loader(settings, mapping_path=map_path).load()])
    return Retriever(settings, client=client, store=store), map_path


# ---------------------------------------------------------------- retrieval

def test_retrieve_returns_cited_hits_and_filters_by_type(indexed):
    retriever, _ = indexed
    r = retriever.retrieve("cylinder block parts", k=5)
    assert len(r.hits) == 5 and r.model_calls == 1
    assert all(h.citation.startswith("data-2 › p.") for h in r.hits)
    tables = retriever.retrieve("cylinder block parts", k=5, type_filter="table")
    assert {h.unit.type for h in tables.hits} == {"table"} and len(tables.hits) == 3
    figures = retriever.retrieve("cylinder block parts", k=5, type_filter="figure")
    assert {h.unit.type for h in figures.hits} == {"figure"}


def test_index_model_mismatch_raises(indexed, fake_sdk):
    retriever, _ = indexed
    retriever.s = retriever.s.model_copy(update={"embed_model": "vendor/other:free"})
    n = len(fake_sdk.calls)
    with pytest.raises(IndexModelMismatch) as exc:
        retriever.retrieve("anything")
    assert "vendor/embed:free/4/caption" in exc.value.message and "vendor/other:free/4/caption" in exc.value.message
    assert "build_index.py --reset" in exc.value.message
    assert len(fake_sdk.calls) == n  # refused before any embedding call


def test_dimension_and_mode_mismatch_raise(settings):
    report = {"embed_model": settings.embed_model, "embed_dims": 2048, "figure_index_mode": "caption"}
    with pytest.raises(IndexModelMismatch):
        check_index_matches(settings, report)
    report = {"embed_model": settings.embed_model, "embed_dims": 4, "figure_index_mode": "image"}
    with pytest.raises(IndexModelMismatch):
        check_index_matches(settings, report)


# ---------------------------------------------------------------- API

def _app(indexed, settings):
    retriever, _ = indexed
    return TestClient(create_app(settings, retriever_factory=lambda s: retriever))


def test_query_generate_false_returns_sources(indexed, settings):
    r = _app(indexed, settings).post("/query", json={"question": "cylinder block", "k": 3, "generate": False})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "retrieved" and len(body["sources"]) == 3
    s = body["sources"][0]
    assert s["rank"] == 1 and s["sourced"] and s["label"].startswith("data-2 › p.")
    assert set(body["timings_ms"]) == {"embed", "search", "generate", "total"}
    assert body["models_used"] == {"embed": "vendor/embed:free"}


def test_query_type_filter(indexed, settings):
    r = _app(indexed, settings).post("/query", json={"question": "x", "k": 5, "type_filter": "figure",
                                                     "generate": False})
    assert {s["type"] for s in r.json()["sources"]} == {"figure"}


@pytest.mark.parametrize("body", [{"question": "   ", "generate": False}, {"question": "x", "k": 0},
                                  {"question": "x", "type_filter": "video"}, {}])
def test_bad_requests_get_400_shape(indexed, settings, body):
    r = _app(indexed, settings).post("/query", json=body)
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_request"


def test_missing_index_is_config_error(settings, client):
    app = TestClient(create_app(settings, retriever_factory=lambda s: Retriever(s, client=client)))
    r = app.post("/query", json={"question": "x", "generate": False})
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "config_error" and "build_index.py" in err["fix"]


# ---------------------------------------------------------------- gold

def test_gold_builder(settings):
    map_path = make_t2_corpus(settings.data_dir)
    qa = json.loads((settings.data_dir / "raw/enginuity/task-2-question-answering/qa_dataset.json").read_text())
    gold = build_gold(qa, json.loads(map_path.read_text()), seed=1)
    assert [g["id"] for g in gold] == ["ent-q001", "ent-q002"]
    assert gold[0]["targets"] == [
        {"type": "figure", "unit_id": "data-2:p0028:figure:001", "document_id": "data-2", "page": 28,
         "source_item": "enginuity-t2/figure_01"},
        {"type": "table", "unit_id": "data-2:p0029:table:001", "document_id": "data-2", "page": 29,
         "source_item": "enginuity-t2/table_01_1"},
        {"type": "table", "unit_id": "data-2:p0030:table:001", "document_id": "data-2", "page": 30,
         "source_item": "enginuity-t2/table_01_2"},
    ]
    assert gold[0]["context"] == "c1" and gold[0]["context_was_cleaned"]
    assert {g["split"] for g in gold} == {"dev", "test"}  # 2 figures, grouped: one each


def test_gold_ids_match_loader(settings):
    map_path = make_t2_corpus(settings.data_dir)
    qa = json.loads((settings.data_dir / "raw/enginuity/task-2-question-answering/qa_dataset.json").read_text())
    gold_ids = {t["unit_id"] for g in build_gold(qa, json.loads(map_path.read_text())) for t in g["targets"]}
    loaded = {u.provenance.unit_id for u in EnginuityTask2Loader(settings, mapping_path=map_path).load().units}
    assert gold_ids <= loaded


def test_clean_context_and_kinds():
    assert clean_context("Reason here. Figure 03 of 10  —  Fuel System Figure 27. Fuel Injector") == "Reason here."
    assert clean_context("No stray text.") == "No stray text."
    assert question_kind("What part number corresponds to the PLATE?") == "part_number"
    assert question_kind("Do the O-rings come included with the liner?") == "included_or_separate"
    assert question_kind("Should I replace all of them?") == "replace_or_check"


# ---------------------------------------------------------------- metrics

def _hit(uid, utype="figure", page=1):
    return {"unit_id": uid, "type": utype, "document_id": "d", "page": page}


def test_metrics_recall_mrr_on_toy_example():
    results = [
        {"targets": [{"type": "figure", "unit_id": "F1", "document_id": "d", "page": 1},
                     {"type": "table", "unit_id": "T1", "document_id": "d", "page": 2}],
         "ranked": [_hit("F1"), _hit("X", "table", 9), _hit("T1", "table", 2)]},   # figure @1, table @3
        {"targets": [{"type": "figure", "unit_id": "F2", "document_id": "d", "page": 5},
                     {"type": "table", "unit_id": "T2", "document_id": "d", "page": 6}],
         "ranked": [_hit("T2", "table", 6), _hit("Y"), _hit("Z"), _hit("F2", page=5)]},  # table @1, figure @4
    ]
    m = compute_layer_a(results, ks=(1, 3, 5))
    fig, tab = m["by_type"]["figure"], m["by_type"]["table"]
    assert m["by_type"]["text"] is None
    assert fig["n"] == 2 and fig["recall@1"] == 0.5 and fig["recall@3"] == 0.5 and fig["recall@5"] == 1.0
    assert fig["mrr@10"] == pytest.approx((1 + 1 / 4) / 2)
    assert tab["recall@1"] == 0.5 and tab["recall@3"] == 1.0 and tab["mrr@10"] == pytest.approx((1 / 3 + 1) / 2)
    assert fig["precision@1"] == 0.5 and fig["precision@5"] == pytest.approx((1 / 5 + 1 / 5) / 2)
    assert m["any"]["recall@1"] == 1.0


def test_page_match_mode_is_looser_than_unit():
    targets = [{"type": "figure", "unit_id": "F1", "document_id": "d", "page": 1}]
    ranked = [_hit("OTHER", "table", 1)]  # right page, wrong unit
    assert first_rank(ranked, targets, "unit") is None
    assert first_rank(ranked, targets, "page") == 1
    assert first_rank(ranked, targets, "page+type") is None


# ---------------------------------------------------------------- run_eval end to end (in-process API)

def test_run_layer_a_through_the_api(indexed, settings, tmp_path):
    retriever, map_path = indexed
    qa = json.loads((settings.data_dir / "raw/enginuity/task-2-question-answering/qa_dataset.json").read_text())
    gold = build_gold(qa, json.loads(map_path.read_text()))
    app = TestClient(create_app(settings, retriever_factory=lambda s: retriever))

    def query(body):
        r = app.post("/query", json=body)
        return r.status_code, r.json()

    results, ops = run_layer_a(gold, query, k=10)
    assert len(results) == 2 and all(len(r["ranked"]) == 5 for r in results)  # only 5 units exist
    m = compute_layer_a(results)
    assert m["by_type"]["figure"]["recall@5"] == 1.0 and m["by_type"]["table"]["recall@5"] == 1.0
    assert ops["query_model_calls"] == 2

    a = {"metrics": m, "questions": results}
    worse = json.loads(json.dumps(a))
    worse["questions"][0]["first_rank"]["figure"] = None
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a)), pb.write_text(json.dumps(worse))
    text = compare(pa, pb)
    assert "worsened (1): ent-q001" in text
