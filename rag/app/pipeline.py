"""build_index: ingest > enrich > embed > upsert > index report."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from .config import Settings
from .enrich import (CAPTION_PROMPT_VERSION, FigureVariant, enrich_units, figure_search_text,
                     search_text_without_model)
from .errors import ConfigError, IndexModelMismatch
from .ingest import IngestResult, load_corpus
from .openrouter import OpenRouterClient
from .schemas import RejectedUnit, Unit
from .store import MemoryStore, QdrantStore, make_store

REPORT_NAME = "index_report.json"


def report_path(settings: Settings) -> Path:
    return settings.data_dir / REPORT_NAME


def read_report(settings: Settings) -> dict | None:
    path = report_path(settings)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def estimate_calls(ingested: list[IngestResult], client: OpenRouterClient, settings: Settings) -> dict:
    """Model calls a build will make, worked out from the caches alone (no network). Variant-aware."""
    variant = FigureVariant.from_settings(settings)
    units = [u for res in ingested for u in res.units]
    tables_by_id = {u.provenance.unit_id: u for u in units if u.type == "table" and u.provenance.unit_id}
    caption_calls = new_texts = new_images = 0
    for u in units:
        if u.type == "figure":
            if not u.artefact_path:
                continue
            image = (settings.data_dir / u.artefact_path).read_bytes()
            if variant.index_mode == "image":
                new_images += 0 if client.is_image_embedding_cached(image) else 1
                continue
            caption = None
            if variant.needs_caption:
                caption = client.cached_caption(image, CAPTION_PROMPT_VERSION)
                if caption is None:
                    caption_calls += 1
                    new_texts += 1
                    continue
            text = figure_search_text(u, caption.strip() if caption else None, variant, tables_by_id)
            if text and not client.is_embedding_cached(text, "document"):
                new_texts += 1
        else:
            text = search_text_without_model(u)
            if text and not client.is_embedding_cached(text, "document"):
                new_texts += 1
    bs = max(1, settings.embed_batch_size)
    embed_calls = math.ceil(new_texts / bs) + math.ceil(new_images / bs)
    return {"caption": caption_calls, "embed": embed_calls, "total": caption_calls + embed_calls}


def spot_check(store: MemoryStore | QdrantStore, data_dir: Path, n: int = 5, seed: int | None = None) -> list[str]:
    """Human provenance spot-check (E2.3): n random stored units, read back from the store."""
    import random

    ids = store.list_ids()
    picked = random.Random(seed).sample(ids, min(n, len(ids)))
    lines = []
    for uid in picked:
        u = store.get(uid)
        if u is None:
            lines.append(f"- {uid}: NOT FOUND in store")
            continue
        p = u.provenance
        art = data_dir / u.artefact_path if u.artefact_path else None
        snippet = " ".join(u.search_text.split())[:160]
        lines.append(
            f"- [{u.type}] {p.document_id} › p.{p.page} › {p.unit_id}\n"
            f"    source: {p.source_path} ({u.meta.get('source_item')})\n"
            f"    artefact: {u.artefact_path} ({'exists' if art and art.exists() else 'MISSING'})\n"
            f"    title/caption: {u.meta.get('manual_title') or (u.table.caption if u.table else '')}\n"
            f"    search_text: {snippet}{'…' if len(u.search_text) > 160 else ''}"
        )
    return lines


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def _index_size(store: MemoryStore | QdrantStore, units: list[Unit], dims: int) -> int:
    if isinstance(store, MemoryStore):
        return _dir_size(store.dir)
    payload = sum(len(u.model_dump_json()) for u in units)
    return len(units) * dims * 4 + payload  # estimate for the server-side collection


def _embed_units(units: list[Unit], client: OpenRouterClient, settings: Settings,
                 variant: FigureVariant) -> list[list[float]]:
    if variant.index_mode != "image":
        return client.embed_texts([u.search_text for u in units], kind="document")
    image_idx = [i for i, u in enumerate(units) if u.type == "figure"]
    text_idx = [i for i, u in enumerate(units) if u.type != "figure"]
    vectors: list[list[float] | None] = [None] * len(units)
    if text_idx:
        for i, v in zip(text_idx, client.embed_texts([units[i].search_text for i in text_idx], kind="document")):
            vectors[i] = v
    if image_idx:
        paths = [settings.data_dir / units[i].artefact_path for i in image_idx]  # type: ignore[operator]
        for i, v in zip(image_idx, client.embed_images(paths)):
            vectors[i] = v
    return vectors  # type: ignore[return-value]


def build_index(
    settings: Settings,
    corpora: list[str],
    *,
    reset: bool = False,
    client: OpenRouterClient | None = None,
    store: MemoryStore | QdrantStore | None = None,
    ingested: list[IngestResult] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    client = client or OpenRouterClient(settings)
    store = store or make_store(settings)
    stats_before = client.stats()

    # 1. ingest
    t = time.perf_counter()
    ingested = ingested if ingested is not None else [load_corpus(c, settings) for c in corpora]
    units = [u for r in ingested for u in r.units]
    rejected: list[RejectedUnit] = [rej for r in ingested for rej in r.rejected]
    timings["ingest"] = time.perf_counter() - t

    # 2. enrich
    t = time.perf_counter()
    variant = FigureVariant.from_settings(settings)
    enriched = enrich_units(units, client, settings.data_dir, variant)
    rejected += enriched.rejected
    timings["enrich"] = time.perf_counter() - t

    # 3. embed (batched, cached). Image mode: figure vectors come from the image, everything else from text.
    t = time.perf_counter()
    vectors = _embed_units(enriched.units, client, settings, variant) if enriched.units else []
    timings["embed"] = time.perf_counter() - t
    dims = len(vectors[0]) if vectors else (settings.embed_dimensions or 0)

    # 4. reset  5. upsert
    t = time.perf_counter()
    if reset:
        store.reset(dims)
    elif store.dims is None:
        raise ConfigError("the vector store has no collection yet", fix="Run build_index.py with --reset.")
    elif vectors and store.dims != dims:
        raise IndexModelMismatch(f"collection has {store.dims}-d vectors but the embedder returned {dims}-d",
                                 fix="Run build_index.py --reset.")
    upsert = store.upsert(enriched.units, vectors) if enriched.units else None
    if upsert:
        rejected += upsert.rejected
    timings["upsert"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0

    stats_after = client.stats()

    def delta(section: str, key: str) -> int:
        return stats_after[section].get(key, 0) - stats_before[section].get(key, 0)

    previous = None if reset else read_report(settings)
    all_corpora = sorted(set(corpora) | set((previous or {}).get("corpora", [])))
    pages = {"native": 0, "scanned": 0, "mixed": 0, "blank": 0}
    ocr = {"pages_ocrd": 0, "pages_failed": 0,
           "threshold": {"mean_conf": settings.ocr_min_conf, "garbled_ratio": settings.ocr_max_garbled}}
    for r in ingested:
        for k, v in r.pages_by_class.items():
            pages[k] = pages.get(k, 0) + v
        ocr["pages_ocrd"] += r.ocr.get("pages_ocrd", 0)
        ocr["pages_failed"] += r.ocr.get("pages_failed", 0)

    report = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "embed_model": settings.embed_model,
        "embed_dims": dims,
        "figure_index_mode": settings.figure_index_mode,
        "index_variant": settings.index_variant(),
        "caption_prompt_version": CAPTION_PROMPT_VERSION if variant.needs_caption else None,
        "vector_backend": "memory" if isinstance(store, MemoryStore) else "qdrant",
        "collection": settings.qdrant_collection if isinstance(store, QdrantStore) else None,
        "corpora": all_corpora,
        "pages_by_class": pages,
        "ocr": ocr,
        "extraction_stats": {r.corpus: r.stats for r in ingested if r.stats},
        "units_by_type": store.count_by_type(),
        "units_this_build": {"ingested": len(units), "enriched": len(enriched.units),
                             "written": len(upsert.accepted) if upsert else 0},
        "rejected": [r.model_dump() for r in rejected],
        "model_calls": {"caption": delta("by_role", "vision"), "embed": delta("by_role", "embed")},
        "cache_hits": {"caption": delta("cache_hits", "caption"), "embed": delta("cache_hits", "embed")},
        "retries": stats_after["total_retries"] - stats_before["total_retries"],
        "caption_models": sorted({u.meta.get("caption_model") for u in enriched.units if u.meta.get("caption_model")}),
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "index_size_bytes": _index_size(store, enriched.units, dims),
        "notes": [n for r in ingested for n in r.notes],
    }
    path = report_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
