"""Readiness checks: one tiny call per model role, plus the API key and the vector store."""

from __future__ import annotations

import io
import json
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Callable

from PIL import Image, ImageDraw

from .config import Settings
from .errors import RagError
from .openrouter import OpenRouterClient

ROLES = ("embed", "vision", "text", "figure")
ROLE_LABELS = {"embed": "Embeddings", "vision": "Vision / captioning", "text": "Text generation",
               "figure": "Figure answers"}


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    model: str | None = None
    ms: int | None = None
    fix: str | None = None


def _tiny_image() -> bytes:
    im = Image.new("RGB", (64, 64), "white")
    ImageDraw.Draw(im).rectangle((16, 16, 48, 48), fill="black")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def check_api_key(settings: Settings) -> CheckResult:
    try:
        settings.require_api_key()
        return CheckResult("api_key", True, "set")
    except RagError as e:
        return CheckResult("api_key", False, e.message, fix=e.fix)


def check_role(client: OpenRouterClient, settings: Settings, role: str) -> CheckResult:
    model = settings.model_for_role(role)
    start = time.perf_counter()
    try:
        if role == "embed":
            vecs = client.embed_texts(["readiness check: torque for relay bracket bolts"], kind="query",
                                      use_cache=False)
            info = client.embed_info
            detail = (f"vector length {len(vecs[0])} (model returned {info.get('returned_length')}; "
                      f"{info.get('dims_path')})")
        elif role == "text":
            reply = client.chat(model, [{"role": "user", "content": "Reply with the single word OK."}],
                                max_tokens=32, role="text")
            detail = f"replied {reply[:40]!r}"
        else:
            reply = client.vision_chat(model, "What shape is shown? Answer in one word.", _tiny_image(),
                                       max_tokens=32, role=role)
            detail = f"replied {reply[:40]!r}"
        ms = int((time.perf_counter() - start) * 1000)
        return CheckResult(f"model:{role}", True, detail, model=model, ms=ms)
    except RagError as e:
        ms = int((time.perf_counter() - start) * 1000)
        return CheckResult(f"model:{role}", False, e.message, model=model, ms=ms, fix=e.fix)


def check_vector_db(settings: Settings) -> CheckResult:
    start = time.perf_counter()
    if settings.vector_backend == "memory":
        index_dir = settings.data_dir / "index"
        try:
            index_dir.mkdir(parents=True, exist_ok=True)
            probe = index_dir / f".probe-{uuid.uuid4().hex}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return CheckResult("vector_db", True, f"memory backend, {index_dir} writable",
                               ms=int((time.perf_counter() - start) * 1000))
        except OSError as e:
            return CheckResult("vector_db", False, f"memory backend: {e}",
                               fix="Check DATA_DIR permissions in rag/.env.")
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        client = QdrantClient(url=settings.qdrant_url, timeout=5, check_compatibility=False)
        name = f"{settings.qdrant_collection}__conncheck_{uuid.uuid4().hex[:8]}"
        client.create_collection(name, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
        created = client.collection_exists(name)
        client.delete_collection(name)
        gone = not client.collection_exists(name)
        n = len(client.get_collections().collections)
        ok = created and gone
        return CheckResult("vector_db", ok,
                           f"qdrant @ {settings.qdrant_url}: create {'OK' if created else 'FAILED'}, "
                           f"delete {'OK' if gone else 'FAILED'}; {n} collection(s)",
                           ms=int((time.perf_counter() - start) * 1000))
    except Exception as e:  # connection refused, timeout, HTTP errors
        return CheckResult("vector_db", False, f"qdrant @ {settings.qdrant_url}: {type(e).__name__}: {e}"[:300],
                           fix="Start Qdrant with `docker compose up -d qdrant`, or set VECTOR_BACKEND=memory.")


def run_readiness(
    settings: Settings,
    roles: tuple[str, ...] = ROLES,
    *,
    include_db: bool = True,
    client_factory: Callable[[Settings], OpenRouterClient] = OpenRouterClient,
) -> list[CheckResult]:
    results = [check_api_key(settings)]
    if results[0].ok:
        client = client_factory(settings)
        results += [check_role(client, settings, r) for r in roles]
    if include_db:
        results.append(check_vector_db(settings))
    return results


def save_results(settings: Settings, results: list[CheckResult]) -> None:
    """Cache the last readiness run so /health can report it without spending model calls."""
    path = settings.data_dir / "diagnostics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "checks": [asdict(r) for r in results]}, indent=2), encoding="utf-8")
