"""Phase 7 experiment switches: each changes one thing, costs what it should, and is recorded/checked."""

import json

import pytest

from app.enrich import FigureVariant, enrich_units, figure_search_text, linked_table_terms
from app.errors import IndexModelMismatch, UpstreamModelError
from app.generate import Answerer
from app.hybrid import BM25Index, fuse, tokenize
from app.ingest import EnginuityTask2Loader
from app.openrouter import OpenRouterClient, RateLimiter
from app.pipeline import build_index, estimate_calls
from app.retrieve import Retriever, check_index_matches
from app.schemas import Hit
from app.store import MemoryStore, index_meta_from_settings
from eval.run_eval import compare, config_diff
from tests.conftest import status_error
from tests.fixtures_t2 import LONG_CAPTION, make_t2_corpus


def _client(settings, fake_sdk):
    return OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None),
                            sleep=lambda s: None)


def _build(settings, fake_sdk, **overrides):
    s = settings.model_copy(update=overrides)
    fake_sdk.chat_reply = LONG_CAPTION
    map_path = make_t2_corpus(s.data_dir)
    client = _client(s, fake_sdk)
    store = MemoryStore(s.data_dir / "index", index_meta=index_meta_from_settings(s))
    ingested = [EnginuityTask2Loader(s, mapping_path=map_path).load()]
    est = estimate_calls(ingested, client, s)
    report = build_index(s, ["enginuity-t2"], reset=True, client=client, store=store, ingested=ingested)
    return s, client, store, report, est


def _figures(store):
    return {u.provenance.unit_id: u for u in store.all_units() if u.type == "figure"}


# ---------------------------------------------------------------- figure search-text variants

def test_baseline_is_caption_only_and_recorded(settings, fake_sdk):
    s, _, store, report, est = _build(settings, fake_sdk)
    assert report["index_variant"] == {"figure_index_mode": "caption", "figure_search_text": "caption",
                                       "figure_linked_table_terms": False}
    assert all(u.search_text == LONG_CAPTION for u in _figures(store).values())
    assert est["caption"] == report["model_calls"]["caption"] == 2


def test_no_caption_ablation_makes_no_vision_calls(settings, fake_sdk):
    s, _, store, report, est = _build(settings, fake_sdk, figure_search_text="title")
    assert fake_sdk.count("chat") == 0 and report["model_calls"]["caption"] == 0 and est["caption"] == 0
    texts = sorted(u.search_text for u in _figures(store).values())
    assert texts == ["Figure 3. Cylinder Block", "Figure 4. Engine End Plates"]
    assert report["caption_prompt_version"] is None


def test_caption_plus_title_and_linked_table_terms(settings, fake_sdk):
    s, _, store, report, est = _build(settings, fake_sdk, figure_search_text="caption+title",
                                      figure_linked_table_terms=True)
    fig = _figures(store)["data-2:p0028:figure:001"]
    lines = fig.search_text.split("\n")
    assert lines[0] == "Figure 3. Cylinder Block" and lines[1] == LONG_CAPTION
    assert lines[2].startswith("Parts: ") and "8923317" in lines[2] and "LINER,CYLINDER" in lines[2]
    assert "23508383" in lines[2]  # from the second linked table
    assert "; EA" not in lines[2] and "; 7" not in lines[2]  # unit of issue, quantities, item numbers skipped
    # tables are unchanged by figure switches
    assert all(u.search_text.startswith("Table: ") for u in store.all_units() if u.type == "table")
    assert est["embed"] >= 1


def test_title_mode_rejects_figure_without_title(settings):
    from app.schemas import Provenance, Unit

    u = Unit(type="figure", search_text="", artefact_path="x.png",
             provenance=Provenance(document_id="d", page=1, unit_id="d:p0001:figure:001"), meta={})
    res = enrich_units([u], None, settings.data_dir, FigureVariant(search_text="title"))
    assert not res.units and "no usable search text" in res.rejected[0].reason


def test_linked_terms_dedupe_and_cap():
    from app.schemas import Provenance, TableData, Unit

    t = Unit(type="table", search_text="t", table=TableData(columns=["ITEM", "PN", "DESC"],
                                                             rows=[["1", "AB-1", "BOLT"], ["2", "AB-1", "BOLT"]]),
             provenance=Provenance(document_id="d", page=2, unit_id="t1"))
    f = Unit(type="figure", search_text="", provenance=Provenance(document_id="d", page=1, unit_id="f1"),
             meta={"linked_unit_ids": ["t1", "missing"], "manual_title": "Figure 1. X"})
    assert linked_table_terms(f, {"t1": t}) == "AB-1; BOLT"
    assert figure_search_text(f, "cap", FigureVariant(linked_table_terms=True), {"t1": t}) == "cap\nParts: AB-1; BOLT"


# ---------------------------------------------------------------- image mode

def test_image_mode_embeds_images_without_captions(settings, fake_sdk):
    s, client, store, report, est = _build(settings, fake_sdk, figure_index_mode="image")
    assert fake_sdk.count("chat") == 0 and report["model_calls"]["caption"] == 0
    image_calls = [kw for kind, kw in fake_sdk.calls if kind == "embed" and isinstance(kw["input"][0], dict)]
    assert len(image_calls) == 1
    part = image_calls[0]["input"][0]["content"][0]
    assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/png;base64,")
    assert report["figure_index_mode"] == "image" and est["embed"] == 2  # 1 text batch + 1 image batch
    n = len(fake_sdk.calls)
    client.embed_images([s.data_dir / u.artefact_path for u in _figures(store).values()])
    assert len(fake_sdk.calls) == n  # cached


def test_image_mode_refusal_names_the_fix(settings, fake_sdk, tmp_path):
    s = settings.model_copy(update={"embed_dimensions": None})
    from PIL import Image

    img = tmp_path / "f.png"
    Image.new("RGB", (10, 10), "white").save(img)
    fake_sdk.queues["embed"].append(status_error(400, "input must be a string"))
    with pytest.raises(UpstreamModelError) as exc:
        _client(s, fake_sdk).embed_images([img])
    assert "did not accept image input" in exc.value.message and "FIGURE_INDEX_MODE=caption" in exc.value.fix


# ---------------------------------------------------------------- index variant check

def test_variant_mismatch_refuses_queries(settings):
    base = {"embed_model": settings.embed_model, "embed_dims": 4, "figure_index_mode": "caption"}
    check_index_matches(settings, base)  # old report without index_variant = baseline
    with pytest.raises(IndexModelMismatch) as exc:
        check_index_matches(settings.model_copy(update={"figure_search_text": "title"}), base)
    assert "FIGURE_SEARCH_TEXT index=caption config=title" in exc.value.message
    built = {**base, "index_variant": {**settings.index_variant(), "figure_linked_table_terms": True}}
    with pytest.raises(IndexModelMismatch):
        check_index_matches(settings, built)


# ---------------------------------------------------------------- BM25 + fusion

def test_tokenize_keeps_part_numbers_whole_and_split():
    toks = tokenize("Replace MS35338-44 and 5310-00-881-0944, then torque.")
    assert "ms35338-44" in toks and "ms35338" in toks and "44" in toks and "5310-00-881-0944" in toks


def _u(uid, text, utype="table"):
    from app.schemas import Provenance, Unit

    return Unit(type=utype, search_text=text, provenance=Provenance(document_id="d", page=1, unit_id=uid))


def test_bm25_finds_exact_part_number_and_filters_type():
    units = [_u("a", "BOLT, MACHINE 6898739"), _u("b", "WASHER MS35338-44"), _u("c", "MS35338-44 figure", "figure")]
    idx = BM25Index(units)
    assert [u.unit_id for u, _ in idx.search("part MS35338-44", 5)][:2] in (["b", "c"], ["c", "b"])
    assert [u.unit_id for u, _ in idx.search("MS35338-44", 5, "table")] == ["b"]
    assert idx.search("nothing matches here", 5) == []


def test_fusion_weights():
    a, b, c = _u("a", "x"), _u("b", "y"), _u("c", "z")
    dense = [Hit(unit=a, score=0.9, rank=1), Hit(unit=b, score=0.5, rank=2)]
    keyword = [(c, 7.0), (b, 3.0)]
    assert [h.unit.unit_id for h in fuse(dense, keyword, 0.0, 3)][:2] == ["a", "b"]
    assert [h.unit.unit_id for h in fuse(dense, keyword, 1.0, 3)][:2] == ["c", "b"]
    mixed = fuse(dense, keyword, 0.5, 3)
    assert mixed[0].unit.unit_id == "b"  # found by both
    by_id = {h.unit.unit_id: h for h in mixed}
    assert by_id["c"].dense_score is None and by_id["a"].dense_score == 0.9 and all(h.fused for h in mixed)
    assert by_id["c"].similarity is None and by_id["a"].similarity == 0.9


def test_hybrid_retrieval_end_to_end_and_mode_recorded(settings, fake_sdk):
    s, client, store, _, _ = _build(settings, fake_sdk)
    s = s.model_copy(update={"hybrid_bm25": True, "bm25_weight": 1.0})
    r = Retriever(s, client=client, store=store).retrieve("23508383", k=3)
    assert r.hits[0].unit.unit_id == "data-2:p0030:table:001" and r.mode == "hybrid (bm25_weight=1.0)"
    dense = Retriever(settings, client=client, store=store).retrieve("23508383", k=3)
    assert dense.mode == "dense" and not dense.hits[0].fused


def test_min_score_floor_uses_dense_similarity_when_fused(settings, fake_sdk):
    s, client, store, _, _ = _build(settings, fake_sdk)
    s = s.model_copy(update={"hybrid_bm25": True, "bm25_weight": 0.5, "min_score": 1.01})
    resp = Answerer(s, Retriever(s, client=client, store=store)).answer("23508383")
    assert resp.status == "abstained" and "below the 1.01 floor" in resp.abstain_reason
    assert resp.meta["retrieval_mode"].startswith("hybrid")


# ---------------------------------------------------------------- compare

def _report(config, index=None, firsts=None):
    return {"config": config, "index": index or {}, "n_questions": 2, "split": "all",
            "metrics": {"by_type": {"figure": {"recall@1": 0.5, "recall@3": 0.5, "recall@5": 1.0, "mrr@10": 0.6}}},
            "questions": [{"id": q, "first_rank": {"figure": r}} for q, r in (firsts or {}).items()]}


def test_config_diff_treats_missing_keys_as_defaults():
    old = _report({"top_k": 5})  # written before the switches existed
    new = _report({"top_k": 5, "hybrid_bm25": False, "figure_search_text": "caption"})
    assert config_diff(old, new) == []
    newer = _report({"top_k": 5, "hybrid_bm25": True})
    assert config_diff(old, newer) == ["  config hybrid_bm25: False -> True"]


def test_compare_warns_when_two_switches_change(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(_report({}, firsts={"q1": 3, "q2": None})))
    b.write_text(json.dumps(_report({"hybrid_bm25": True, "figure_search_text": "title"},
                                    firsts={"q1": 1, "q2": None})))
    out = compare(a, b)
    assert "config hybrid_bm25: False -> True" in out and "WARNING: more than one switch" in out
    assert "improved (1): q1 (3->1)" in out
