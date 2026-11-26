import numpy as np

from app.cache import CaptionCache, EmbeddingCache, caption_cache_key, embedding_cache_key
from app.diagnostics import check_vector_db, run_readiness


def test_cache_keys_include_model():
    assert caption_cache_key(b"img", "v1", "m1") != caption_cache_key(b"img", "v1", "m2")
    assert embedding_cache_key("m1", 1024, "", "t") != embedding_cache_key("m2", 1024, "", "t")
    assert embedding_cache_key("m", 1024, "", "t") != embedding_cache_key("m", 2048, "", "t")
    assert embedding_cache_key("m", 1024, "q: ", "t") != embedding_cache_key("m", 1024, "", "q: t")


def test_caches_round_trip(tmp_path):
    cc = CaptionCache(tmp_path / "c")
    assert cc.get("k") is None
    cc.put("k", {"text": "hello"})
    assert cc.get("k") == {"text": "hello"}
    ec = EmbeddingCache(tmp_path / "e")
    ec.put("k", np.array([1.0, 2.0]))
    assert np.allclose(ec.get("k"), [1.0, 2.0])


def test_memory_backend_check_passes(settings):
    result = check_vector_db(settings)
    assert result.ok and "memory" in result.detail


def test_readiness_reports_each_role(settings, client):
    results = run_readiness(settings, client_factory=lambda s: client)
    names = [r.name for r in results]
    assert names == ["api_key", "model:embed", "model:vision", "model:text", "model:figure", "vector_db"]
    assert all(r.ok for r in results)
    assert "vector length 4" in results[1].detail


def test_readiness_stops_before_model_calls_without_key(settings, fake_sdk):
    settings.openrouter_api_key = ""
    results = run_readiness(settings, include_db=False)
    assert [r.name for r in results] == ["api_key"] and not results[0].ok
    assert fake_sdk.calls == []
