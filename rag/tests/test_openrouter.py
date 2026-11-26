import base64
import io

import numpy as np
import openai
import httpx
import pytest
from PIL import Image

from app.errors import ConfigError, ModelRetiredError, UpstreamModelError
from app.openrouter import EMPTY_RESPONSE_MSG, RateLimiter, image_data_uri
from tests.conftest import chat_response, embed_response, status_error


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- error mapping and retries

def test_404_no_endpoints_raises_model_retired_without_retry(client, fake_sdk):
    fake_sdk.queues["chat"].append(status_error(404, "No endpoints found for vendor/text:free"))
    with pytest.raises(ModelRetiredError) as exc:
        client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8, role="text")
    assert fake_sdk.count("chat") == 1
    assert "vendor/text:free" in exc.value.message
    assert "TEXT_MODEL" in exc.value.fix


def test_invalid_model_id_400_is_treated_as_retired(client, fake_sdk):
    fake_sdk.queues["chat"].append(status_error(400, "nvidia/nope:free is not a valid model ID"))
    with pytest.raises(ModelRetiredError) as exc:
        client.chat("nvidia/nope:free", [{"role": "user", "content": "hi"}], 8, role="figure")
    assert fake_sdk.count("chat") == 1 and "FIGURE_MODEL" in exc.value.fix


@pytest.mark.parametrize("status", [401, 402, 403])
def test_auth_and_credit_errors_raise_config_error(client, fake_sdk, status):
    fake_sdk.queues["chat"].append(status_error(status, "nope"))
    with pytest.raises(ConfigError):
        client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8)
    assert fake_sdk.count("chat") == 1


def test_moderation_403_is_upstream_not_config(client, fake_sdk):
    fake_sdk.queues["chat"].append(status_error(403, "Input flagged by moderation"))
    with pytest.raises(UpstreamModelError) as exc:
        client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8)
    assert not isinstance(exc.value, ConfigError)


def test_429_is_retried_then_succeeds(client, fake_sdk):
    fake_sdk.queues["chat"] += [status_error(429), status_error(429), chat_response("fine")]
    assert client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8) == "fine"
    assert fake_sdk.count("chat") == 3
    assert client.stats()["by_model"]["vendor/text:free"]["retries"] == 2


def test_retry_after_header_is_honoured(settings, fake_sdk):
    from app.openrouter import OpenRouterClient
    slept: list[float] = []
    c = OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None),
                         sleep=slept.append)
    fake_sdk.queues["chat"] += [status_error(429, headers={"retry-after": "7"}), chat_response("ok")]
    c.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8)
    assert slept == [7.0]


def test_timeouts_are_retried(client, fake_sdk):
    req = httpx.Request("POST", "https://openrouter.test")
    fake_sdk.queues["chat"] += [openai.APITimeoutError(request=req), chat_response("ok")]
    assert client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8) == "ok"


def test_persistent_5xx_names_model_and_role(client, fake_sdk):
    fake_sdk.queues["chat"] += [status_error(502)] * 3  # max_retries=2 -> 3 attempts
    with pytest.raises(UpstreamModelError) as exc:
        client.vision_chat("vendor/vision-a:free", "q", _png(10, 10), role="figure")
    assert fake_sdk.count("chat") == 3
    assert "vendor/vision-a:free" in exc.value.message and "figure" in exc.value.message
    assert exc.value.model == "vendor/vision-a:free" and exc.value.role == "figure"


def test_error_in_200_body_is_detected(client, fake_sdk):
    from types import SimpleNamespace
    body_err = SimpleNamespace(choices=None, model_extra={"error": {"code": 400, "message": "bad input"}})
    fake_sdk.queues["chat"].append(body_err)
    with pytest.raises(UpstreamModelError, match="bad input"):
        client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8)
    assert fake_sdk.count("chat") == 1


# ---------------------------------------------------------------- chat specifics

@pytest.mark.parametrize("content", [None, "", "   \n"])
def test_empty_chat_content_raises(client, fake_sdk, content):
    fake_sdk.queues["chat"].append(chat_response(content))
    with pytest.raises(UpstreamModelError, match=EMPTY_RESPONSE_MSG):
        client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8)
    assert fake_sdk.count("chat") == 1


def test_reasoning_off_is_sent(client, fake_sdk):
    client.chat("vendor/text:free", [{"role": "user", "content": "hi"}], 8)
    assert fake_sdk.calls[0][1]["extra_body"] == {"reasoning": {"enabled": False}}
    assert fake_sdk.calls[0][1]["temperature"] == 0


def test_image_is_downscaled_to_max_side():
    uri = image_data_uri(_png(4000, 2000), 1600)
    raw = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        assert max(im.size) == 1600


def test_vision_chat_sends_image_part(client, fake_sdk):
    client.vision_chat("vendor/vision-a:free", "what?", _png(20, 20), context_text="ctx")
    content = fake_sdk.calls[0][1]["messages"][-1]["content"]
    assert content[0]["type"] == "text" and "ctx" in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


# ---------------------------------------------------------------- embeddings

def test_embeddings_are_batched(client, fake_sdk):
    vecs = client.embed_texts([f"t{i}" for i in range(40)], kind="document")
    assert len(vecs) == 40
    assert fake_sdk.count("embed") == 3  # 16 + 16 + 8


def test_embedding_cache_hit_makes_no_call(client, fake_sdk):
    first = client.embed_texts(["a", "b"], kind="document")
    n = fake_sdk.count("embed")
    second = client.embed_texts(["a", "b"], kind="document")
    assert fake_sdk.count("embed") == n
    assert np.allclose(first, second)
    assert client.stats()["cache_hits"]["embed"] == 2


def test_query_and_document_prefixes_are_applied(settings, fake_sdk):
    from app.openrouter import OpenRouterClient
    settings.embed_query_prefix = "query: "
    c = OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None))
    c.embed_texts(["x"], kind="query")
    assert fake_sdk.calls[0][1]["input"] == ["query: x"]


def test_embedding_truncated_and_normalised(client, fake_sdk):
    fake_sdk.queues["embed"].append(embed_response([[3.0, 4.0, 0, 0, 9, 9, 9, 9]]))
    [vec] = client.embed_texts(["x"], kind="document")
    assert len(vec) == 4
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert np.allclose(vec, [0.6, 0.8, 0, 0])
    assert client.embed_info["dims_path"] == "client-side truncation"


def test_dimensions_param_falls_back_when_rejected(client, fake_sdk):
    fake_sdk.queues["embed"].append(status_error(400, "unknown parameter: dimensions"))
    client.embed_texts(["x"], kind="document")
    client.embed_texts(["y"], kind="document")
    sent = [kw for k, kw in fake_sdk.calls if k == "embed"]
    assert "dimensions" in sent[0]
    assert "dimensions" not in sent[1] and "dimensions" not in sent[2]


def test_embedding_shorter_than_configured_dims_raises(client, fake_sdk):
    fake_sdk.queues["embed"].append(embed_response([[1.0, 2.0]]))
    with pytest.raises(UpstreamModelError, match="EMBED_DIMENSIONS"):
        client.embed_texts(["x"], kind="document")


# ---------------------------------------------------------------- captions

def test_caption_cache_hit_makes_no_call(client, fake_sdk, tmp_path):
    img = tmp_path / "fig.png"
    img.write_bytes(_png(30, 30))
    fake_sdk.chat_reply = "Exploded view of the water pump assembly with callouts 1-12."
    first = client.caption_image(img, "describe", "v1")
    assert not first.cached and fake_sdk.count("chat") == 1
    second = client.caption_image(img, "describe", "v1")
    assert second.cached and second.text == first.text and fake_sdk.count("chat") == 1


def test_caption_prompt_version_change_misses_cache(client, fake_sdk, tmp_path):
    img = tmp_path / "fig.png"
    img.write_bytes(_png(30, 30))
    client.caption_image(img, "describe", "v1")
    client.caption_image(img, "describe", "v2")
    assert fake_sdk.count("chat") == 2


def test_caption_falls_back_and_records_model(client, fake_sdk, tmp_path):
    img = tmp_path / "fig.png"
    img.write_bytes(_png(30, 30))
    fake_sdk.queues["chat"].append(status_error(404, "No endpoints found"))
    result = client.caption_image(img, "describe", "v1")
    assert result.model == "vendor/vision-b:free"
    assert [kw["model"] for _, kw in fake_sdk.calls] == ["vendor/vision-a:free", "vendor/vision-b:free"]


# ---------------------------------------------------------------- throttle

def test_rate_limiter_spaces_calls():
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(rpm=20, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait()
    assert slept == [3.0, 3.0]
