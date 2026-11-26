"""The only module that calls the model API (OpenRouter, OpenAI-compatible)."""

from __future__ import annotations

import base64
import io
import random
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import httpx
import numpy as np
import openai
from PIL import Image

from .cache import CaptionCache, EmbeddingCache, caption_cache_key, embedding_cache_key
from .config import Settings
from .errors import ROLE_ENV_VARS, ConfigError, ModelRetiredError, RagError, UpstreamModelError

EMPTY_RESPONSE_MSG = "empty response — reasoning may have consumed the token budget"
_MODERATION_WORDS = ("moderation", "flagged", "content_policy", "guardrail", "blocked", "refusal")


class RateLimiter:
    """Keeps calls at or below `rpm` by spacing them at least 60/rpm seconds apart."""

    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / max(rpm, 1)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_at: float | None = None

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            if self._next_at is not None and now < self._next_at:
                self._sleep(self._next_at - now)
                now = self._next_at
            self._next_at = now + self.interval


_GLOBAL_LIMITERS: dict[int, RateLimiter] = {}
_GLOBAL_LOCK = threading.Lock()


def process_limiter(rpm: int) -> RateLimiter:
    with _GLOBAL_LOCK:
        if rpm not in _GLOBAL_LIMITERS:
            _GLOBAL_LIMITERS[rpm] = RateLimiter(rpm)
        return _GLOBAL_LIMITERS[rpm]


@dataclass
class CaptionResult:
    text: str
    model: str
    cached: bool


class _BodyError(Exception):
    """An error carried in a 200 response body."""

    def __init__(self, code: int | None, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _is_retryable(status: int | None) -> bool:
    return status is None or status in (408, 429) or status >= 500


def _status_detail(exc: openai.APIStatusError) -> str:
    msg = getattr(exc, "message", None) or str(exc)
    return f"HTTP {exc.status_code}: {msg}"[:400]


def _retry_after(exc: openai.APIStatusError) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, ValueError):
        return None


def image_data_uri(source: Path | bytes, max_side: int) -> str:
    """Downscale to `max_side` on the long side and encode as a base64 PNG data URI."""
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class OpenRouterClient:
    def __init__(
        self,
        settings: Settings,
        *,
        sdk_client: Any | None = None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        api_key = settings.require_api_key()  # before any network object exists
        self.s = settings
        self._sdk = sdk_client or openai.OpenAI(
            api_key=api_key,
            base_url=settings.openrouter_base_url,
            max_retries=0,
            timeout=settings.request_timeout_s,
            default_headers={"X-Title": "manual-rag-lab"},
        )
        self._limiter = limiter or process_limiter(settings.requests_per_minute)
        self._sleep = sleep
        self._captions = CaptionCache(settings.data_dir / "cache" / "captions")
        self._embeddings = EmbeddingCache(settings.data_dir / "cache" / "embeddings")
        self._calls: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "retries": 0, "failures": 0})
        self._role_calls: dict[str, int] = defaultdict(int)
        self._cache_hits: dict[str, int] = defaultdict(int)
        self._dims_param_supported: bool | None = None
        self.embed_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ core call loop

    def _call(self, role: str, model: str, fn: Callable[[], Any], validate: Callable[[Any], Any]) -> Any:
        attempts = self.s.max_retries + 1
        last = ""
        for attempt in range(attempts):
            self._limiter.wait()
            self._calls[model]["calls"] += 1
            self._role_calls[role] += 1
            retry_after = None
            try:
                return validate(fn())
            except openai.APIStatusError as e:
                status, detail, retry_after = e.status_code, _status_detail(e), _retry_after(e)
            except (openai.APITimeoutError, openai.APIConnectionError) as e:
                status, detail = None, f"{type(e).__name__}: {e}"
            except _BodyError as e:
                status, detail = e.code, f"error in response body: {e.message}"[:400]
            except RagError:
                self._calls[model]["failures"] += 1
                raise
            if not _is_retryable(status):
                self._calls[model]["failures"] += 1
                raise self._fatal(status, detail, model, role)
            last = detail
            if attempt < attempts - 1:
                self._calls[model]["retries"] += 1
                self._sleep(self._backoff(attempt, retry_after))
        self._calls[model]["failures"] += 1
        env_var = ROLE_ENV_VARS.get(role, "the slug")
        raise UpstreamModelError(
            f"{role} model '{model}' failed after {attempts} attempts: {last}",
            model=model,
            role=role,
            fix=f"Wait a minute and retry, or set a different {env_var} in rag/.env.",
        )

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, 60.0)
        return min(30.0, 2.0 * 2**attempt) * (0.5 + random.random())

    def _fatal(self, status: int | None, detail: str, model: str, role: str) -> RagError:
        if status == 404:
            return ModelRetiredError(model, role, detail)
        if status == 400 and re.search(r"not a valid model|model .*(not found|does not exist)", detail, re.I):
            return ModelRetiredError(model, role, detail, status=400)
        if status == 401:
            return ConfigError(
                f"OpenRouter rejected the API key ({detail}).",
                model=model, role=role, status=401,
                fix="Check OPENROUTER_API_KEY in rag/.env (no spaces or quotes).",
            )
        if status == 402:
            return ConfigError(
                f"OpenRouter reports insufficient credits ({detail}).",
                model=model, role=role, status=402,
                fix="Use a ':free' slug or add credits at https://openrouter.ai/settings/credits.",
            )
        if status == 403 and not any(w in detail.lower() for w in _MODERATION_WORDS):
            return ConfigError(
                f"OpenRouter refused the request ({detail}).",
                model=model, role=role, status=403,
                fix="Check the key's permissions and OPENROUTER_API_KEY in rag/.env.",
            )
        return UpstreamModelError(
            f"{role} model '{model}' rejected the request: {detail}",
            model=model, role=role, status=status,
        )

    @staticmethod
    def _body_error(resp: Any) -> _BodyError:
        extra = getattr(resp, "model_extra", None) or {}
        err = extra.get("error") if isinstance(extra, dict) else None
        if isinstance(err, dict):
            code = err.get("code")
            return _BodyError(code if isinstance(code, int) else None, str(err.get("message", err)))
        return _BodyError(None, "response had no choices/data")

    # ------------------------------------------------------------------ embeddings

    def embed_texts(
        self, texts: list[str], kind: Literal["query", "document"], *, use_cache: bool = True
    ) -> list[list[float]]:
        model = self.s.embed_model
        dims = self.s.embed_dimensions
        prefix = self.s.embed_query_prefix if kind == "query" else self.s.embed_doc_prefix
        keys = [embedding_cache_key(model, dims, prefix, t) for t in texts]
        out: list[np.ndarray | None] = [None] * len(texts)
        misses: list[int] = []
        for i, key in enumerate(keys):
            cached = self._embeddings.get(key) if use_cache else None
            if cached is not None:
                out[i] = cached
                self._cache_hits["embed"] += 1
            else:
                misses.append(i)
        bs = max(1, self.s.embed_batch_size)
        for start in range(0, len(misses), bs):
            batch = misses[start : start + bs]
            vectors = self._embed_batch(model, [prefix + texts[i] for i in batch])
            for i, vec in zip(batch, vectors):
                fitted = self._fit_dims(vec, dims, model)
                if use_cache:
                    self._embeddings.put(keys[i], fitted)
                out[i] = fitted
        return [v.astype(float).tolist() for v in out]  # type: ignore[union-attr]

    @staticmethod
    def image_embedding_text_key(image_bytes: bytes) -> str:
        import hashlib

        return "image-sha256:" + hashlib.sha256(image_bytes).hexdigest()

    def is_image_embedding_cached(self, image_bytes: bytes) -> bool:
        key = embedding_cache_key(self.s.embed_model, self.s.embed_dimensions, "",
                                  self.image_embedding_text_key(image_bytes))
        return self._embeddings.get(key) is not None

    def embed_images(self, images: list[Path], *, use_cache: bool = True) -> list[list[float]]:
        """Direct image embedding (FIGURE_INDEX_MODE=image), via OpenRouter's multimodal `content` input.

        Only some embedding models accept images; a refusal is reported with a fix, never silently skipped.
        """
        model, dims = self.s.embed_model, self.s.embed_dimensions
        raw = [Path(p).read_bytes() for p in images]
        keys = [embedding_cache_key(model, dims, "", self.image_embedding_text_key(b)) for b in raw]
        out: list[np.ndarray | None] = [None] * len(images)
        misses = []
        for i, key in enumerate(keys):
            cached = self._embeddings.get(key) if use_cache else None
            if cached is not None:
                out[i] = cached
                self._cache_hits["embed"] += 1
            else:
                misses.append(i)
        bs = max(1, self.s.embed_batch_size)
        for start in range(0, len(misses), bs):
            batch = misses[start: start + bs]
            inputs = [{"content": [{"type": "image_url",
                                    "image_url": {"url": image_data_uri(raw[i], self.s.figure_max_side_px)}}]}
                      for i in batch]
            try:
                vectors = self._embed_batch(model, inputs)  # type: ignore[arg-type]
            except UpstreamModelError as e:
                if e.status in (400, 415, 422):
                    raise UpstreamModelError(
                        f"embed model '{model}' did not accept image input: {e.message}",
                        model=model, role="embed", status=e.status,
                        fix="Use FIGURE_INDEX_MODE=caption, or set EMBED_MODEL to a multimodal embedding slug "
                            "(then rebuild with --reset).") from e
                raise
            for i, vec in zip(batch, vectors):
                fitted = self._fit_dims(vec, dims, model)
                if use_cache:
                    self._embeddings.put(keys[i], fitted)
                out[i] = fitted
        return [v.astype(float).tolist() for v in out]  # type: ignore[union-attr]

    def _embed_batch(self, model: str, inputs: list[Any]) -> list[list[float]]:
        dims = self.s.embed_dimensions
        send_dims = dims is not None and self._dims_param_supported is not False

        def validate(resp: Any) -> list[list[float]]:
            data = getattr(resp, "data", None)
            if not data:
                raise self._body_error(resp)
            items = sorted(data, key=lambda d: getattr(d, "index", 0))
            vectors = [list(getattr(d, "embedding", None) or []) for d in items]
            if len(vectors) != len(inputs) or any(not v for v in vectors):
                raise UpstreamModelError(
                    f"embed model '{model}' returned {len(vectors)} vectors for {len(inputs)} inputs",
                    model=model, role="embed",
                )
            return vectors

        def call(with_dims: bool) -> Callable[[], Any]:
            kwargs: dict[str, Any] = {"model": model, "input": inputs, "encoding_format": "float"}
            if with_dims:
                kwargs["dimensions"] = dims
            return lambda: self._sdk.embeddings.create(**kwargs)

        try:
            vectors = self._call("embed", model, call(send_dims), validate)
        except UpstreamModelError as e:
            if not (send_dims and e.status in (400, 422)):
                raise
            self._dims_param_supported = False
            vectors = self._call("embed", model, call(False), validate)
        if send_dims and self._dims_param_supported is None:
            self._dims_param_supported = len(vectors[0]) == dims
        return vectors

    def _fit_dims(self, vec: list[float], dims: int | None, model: str) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        native = arr.shape[0]
        if dims is None:
            path = "native"
        elif native == dims:
            path = "server (dimensions parameter)" if self._dims_param_supported else "native = configured"
        elif native > dims:
            arr = arr[:dims]
            path = "client-side truncation"
        else:
            raise UpstreamModelError(
                f"embed model '{model}' returned {native}-d vectors but EMBED_DIMENSIONS={dims}",
                model=model, role="embed",
                fix=f"Set EMBED_DIMENSIONS to {native} or less (or blank for native) and rebuild the index.",
            )
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        self.embed_info = {"returned_length": native, "vector_length": int(arr.shape[0]), "dims_path": path}
        return arr

    # ------------------------------------------------------------------ chat / vision

    def chat(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float = 0.0,
        *,
        role: str = "text",
        reasoning_off: bool = True,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
        }
        if reasoning_off:
            kwargs["extra_body"] = {"reasoning": self.s.reasoning_off_param}

        def validate(resp: Any) -> str:
            choices = getattr(resp, "choices", None)
            if not choices:
                raise self._body_error(resp)
            content = getattr(choices[0].message, "content", None)
            if not isinstance(content, str) or not content.strip():
                raise UpstreamModelError(
                    f"{role} model '{model}': {EMPTY_RESPONSE_MSG}",
                    model=model, role=role,
                    fix="Raise max_tokens, check REASONING_OFF, or pick a non-reasoning slug.",
                )
            return content.strip()

        return self._call(role, model, lambda: self._sdk.chat.completions.create(**kwargs), validate)

    def vision_chat(
        self,
        model: str,
        question: str,
        image: Path | bytes,
        context_text: str = "",
        max_tokens: int = 300,
        *,
        role: str = "figure",
        system: str | None = None,
    ) -> str:
        text = question if not context_text else f"{question}\n\nSources:\n{context_text}"
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": image_data_uri(image, self.s.figure_max_side_px)}},
                ],
            }
        )
        return self.chat(model, messages, max_tokens, role=role)

    def caption_image(
        self, image_path: Path, prompt: str, prompt_version: str, max_tokens: int = 400
    ) -> CaptionResult:
        image_bytes = Path(image_path).read_bytes()
        models = [self.s.vision_model] + [m for m in self.s.fallback_models if m != self.s.vision_model]
        for model in models:
            hit = self._captions.get(caption_cache_key(image_bytes, prompt_version, model))
            if hit is not None:
                self._cache_hits["caption"] += 1
                return CaptionResult(text=hit["text"], model=model, cached=True)
        errors: list[str] = []
        for model in models:
            try:
                text = self.vision_chat(model, prompt, image_bytes, max_tokens=max_tokens, role="vision")
            except UpstreamModelError as e:
                errors.append(e.message)
                continue
            self._captions.put(
                caption_cache_key(image_bytes, prompt_version, model),
                {"text": text, "model": model, "prompt_version": prompt_version,
                 "image": Path(image_path).name, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
            )
            return CaptionResult(text=text, model=model, cached=False)
        raise UpstreamModelError(
            "all vision models failed to caption the image: " + " | ".join(errors),
            model=models[0], role="vision",
            fix="Set VISION_MODEL / VISION_FALLBACK_MODELS in rag/.env to live slugs.",
        )

    # ------------------------------------------------------------------ cache lookups (no network)

    def cached_caption(self, image_bytes: bytes, prompt_version: str) -> str | None:
        models = [self.s.vision_model] + self.s.fallback_models
        for model in models:
            hit = self._captions.get(caption_cache_key(image_bytes, prompt_version, model))
            if hit is not None:
                return hit["text"]
        return None

    def is_embedding_cached(self, text: str, kind: Literal["query", "document"]) -> bool:
        prefix = self.s.embed_query_prefix if kind == "query" else self.s.embed_doc_prefix
        key = embedding_cache_key(self.s.embed_model, self.s.embed_dimensions, prefix, text)
        return self._embeddings.get(key) is not None

    # ------------------------------------------------------------------ account + stats

    def key_info(self) -> dict:
        """GET /key (not a model call): credit and free-tier daily usage."""
        resp = httpx.get(
            f"{self.s.openrouter_base_url.rstrip('/')}/key",
            headers={"Authorization": f"Bearer {self.s.openrouter_api_key}"},
            timeout=15,
        )
        if resp.status_code == 401:
            raise ConfigError("OpenRouter rejected the API key (401).",
                              fix="Check OPENROUTER_API_KEY in rag/.env.")
        resp.raise_for_status()
        return resp.json().get("data", {})

    def stats(self) -> dict:
        return {
            "by_model": {m: dict(v) for m, v in self._calls.items()},
            "by_role": dict(self._role_calls),
            "cache_hits": dict(self._cache_hits),
            "total_calls": sum(v["calls"] for v in self._calls.values()),
            "total_retries": sum(v["retries"] for v in self._calls.values()),
        }
