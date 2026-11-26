import json

from app.ingest import EnginuityTask2Loader
from app.openrouter import OpenRouterClient, RateLimiter
from app.pipeline import build_index, estimate_calls, spot_check
from app.store import MemoryStore, index_meta_from_settings
from tests.fixtures_t2 import LONG_CAPTION, make_t2_corpus


def _build(settings, fake_sdk, reset=True):
    map_path = make_t2_corpus(settings.data_dir)
    client = OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None),
                              sleep=lambda s: None)
    store = MemoryStore(settings.data_dir / "index", index_meta=index_meta_from_settings(settings))
    ingested = [EnginuityTask2Loader(settings, mapping_path=map_path).load()]
    report = build_index(settings, ["enginuity-t2"], reset=reset, client=client, store=store, ingested=ingested)
    return report, client, store, ingested


def test_build_writes_index_and_report(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    report, _, store, _ = _build(settings, fake_sdk)
    assert report["units_by_type"] == {"text": 0, "figure": 2, "table": 3}
    assert report["model_calls"] == {"caption": 2, "embed": 1}  # 5 texts in one batch of 16
    assert report["embed_model"] == "vendor/embed:free" and report["embed_dims"] == 4
    assert report["figure_index_mode"] == "caption"
    assert [r["reason"] for r in report["rejected"]] == ["no page mapping for figure"]
    saved = json.loads((settings.data_dir / "index_report.json").read_text(encoding="utf-8"))
    assert saved["units_by_type"] == report["units_by_type"]
    hit = store.get("data-2:p0028:figure:001")
    assert hit.search_text == LONG_CAPTION and hit.meta["manual_title"] == "Figure 3. Cylinder Block"


def test_second_run_makes_zero_model_calls(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    _build(settings, fake_sdk)
    calls_after_first = len(fake_sdk.calls)
    report, *_ = _build(settings, fake_sdk)
    assert len(fake_sdk.calls) == calls_after_first
    assert report["model_calls"] == {"caption": 0, "embed": 0}
    assert report["cache_hits"] == {"caption": 2, "embed": 5}


def test_rebuild_twice_same_counts(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    first, *_ = _build(settings, fake_sdk)
    second, *_ = _build(settings, fake_sdk)
    assert first["units_by_type"] == second["units_by_type"]


def test_generic_caption_units_are_rejected_not_indexed(settings, fake_sdk):
    fake_sdk.chat_reply = "A diagram."
    report, _, store, _ = _build(settings, fake_sdk)
    assert report["units_by_type"]["figure"] == 0
    assert sum("too short" in r["reason"] for r in report["rejected"]) == 2


def test_estimate_calls_uses_caches(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    _, client, _, ingested = _build(settings, fake_sdk)
    assert estimate_calls(ingested, client, settings) == {"caption": 0, "embed": 0, "total": 0}
    fresh = settings.model_copy(update={"embed_model": "vendor/other-embed:free"})
    fresh_client = OpenRouterClient(fresh, sdk_client=fake_sdk)
    assert estimate_calls(ingested, fresh_client, fresh) == {"caption": 0, "embed": 1, "total": 1}


def test_spot_check_reads_units_back(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    _, _, store, _ = _build(settings, fake_sdk)
    lines = spot_check(store, settings.data_dir, n=5, seed=1)
    assert len(lines) == 5
    assert all("data-2 › p." in line and "exists" in line for line in lines)
