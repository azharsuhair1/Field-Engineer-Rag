"""Shared fixtures. Tests never touch the network: the OpenAI SDK client is replaced by a fake."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import openai
import pytest

from app.config import Settings
from app.openrouter import OpenRouterClient, RateLimiter


def status_error(status: int, message: str = "error", headers: dict | None = None) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://openrouter.test/api/v1/x")
    response = httpx.Response(status, request=request, headers=headers or {})
    cls = {400: openai.BadRequestError, 401: openai.AuthenticationError, 403: openai.PermissionDeniedError,
           404: openai.NotFoundError, 429: openai.RateLimitError}.get(
        status, openai.InternalServerError if status >= 500 else openai.APIStatusError)
    return cls(message, response=response, body={"code": status, "message": message})


def hash_vector(text: str, dim: int) -> list[float]:
    """Deterministic pseudo-embedding: the same text always gives the same vector."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    return np.random.default_rng(seed).normal(size=dim).tolist()


def chat_response(content: str | None) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], model_extra={})


def embed_response(vectors: list[list[float]]) -> Any:
    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vectors)],
                           model_extra={})


class FakeSDK:
    """Mimics openai.OpenAI: `.embeddings.create` and `.chat.completions.create`.

    Queue responses or exceptions per endpoint; when the queue is empty a default handler answers.
    """

    def __init__(self, embed_dim: int = 8) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.queues: dict[str, list[Any]] = {"embed": [], "chat": []}
        self.embed_dim = embed_dim
        self.chat_reply = "OK"
        self.embeddings = SimpleNamespace(create=lambda **kw: self._handle("embed", kw))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: self._handle("chat", kw)))

    def _handle(self, kind: str, kwargs: dict) -> Any:
        self.calls.append((kind, kwargs))
        if self.queues[kind]:
            item = self.queues[kind].pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if kind == "embed":
            return embed_response([hash_vector(t if isinstance(t, str) else repr(t), self.embed_dim)
                                   for t in kwargs["input"]])
        return chat_response(self.chat_reply)

    def count(self, kind: str) -> int:
        return sum(1 for k, _ in self.calls if k == kind)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        openrouter_api_key="test-key",
        data_dir=tmp_path / "data",
        requests_per_minute=60000,
        max_retries=2,
        embed_dimensions=4,
        embed_batch_size=16,
        vision_model="vendor/vision-a:free",
        vision_fallback_models="vendor/vision-b:free",
        text_model="vendor/text:free",
        figure_model="vendor/vision-a:free",
        embed_model="vendor/embed:free",
        vector_backend="memory",
    )


@pytest.fixture
def fake_sdk() -> FakeSDK:
    return FakeSDK()


@pytest.fixture
def client(settings, fake_sdk) -> OpenRouterClient:
    return OpenRouterClient(settings, sdk_client=fake_sdk,
                            limiter=RateLimiter(60000, sleep=lambda s: None), sleep=lambda s: None)
