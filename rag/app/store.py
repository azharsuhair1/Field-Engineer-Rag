"""Vector-store interface with two backends (Qdrant, in-memory). Provenance is enforced on write: fail closed."""

from __future__ import annotations

import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import Settings
from .errors import ConfigError
from .schemas import UNIT_TYPES, Hit, RejectedUnit, TableData, Unit, UnitType, UpsertResult

log = logging.getLogger(__name__)

_PAYLOAD_INDEX_FIELDS = ("type", "document_id")


class VectorStore(Protocol):
    def reset(self, dims: int) -> None: ...
    def upsert(self, units: list[Unit], vectors: list[list[float]]) -> UpsertResult: ...
    def search(self, vector: list[float], k: int, type_filter: UnitType | None = None) -> list[Hit]: ...
    def get(self, unit_id: str) -> Unit | None: ...
    def count_by_type(self) -> dict[str, int]: ...
    def list_ids(self) -> list[str]: ...
    def all_units(self) -> list[Unit]: ...


# ---------------------------------------------------------------------------- shared helpers

def provenance_problem(unit: Unit) -> str | None:
    """Return why a unit may not be written, or None if its provenance is complete."""
    p = unit.provenance
    missing = []
    if not (isinstance(p.document_id, str) and p.document_id.strip()):
        missing.append("document_id")
    if not isinstance(p.page, int) or isinstance(p.page, bool) or p.page < 1:
        missing.append("page")
    if not (isinstance(p.unit_id, str) and p.unit_id.strip()):
        missing.append("unit_id")
    if missing:
        return "missing provenance: " + ", ".join(missing)
    return None


def _vector_problem(vector: list[float], dims: int) -> str | None:
    if len(vector) != dims:
        return f"vector has {len(vector)} dims, collection expects {dims}"
    if not all(math.isfinite(x) for x in vector):
        return "vector contains NaN or infinity"
    if not any(vector):
        return "vector is all zeros"
    return None


def _source(unit: Unit) -> str | None:
    return unit.provenance.source_path or unit.meta.get("source_item")


def point_id(unit_id: str) -> str:
    """Qdrant needs a UUID or integer id; derive a stable one from the unit id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, unit_id))


def unit_to_payload(unit: Unit, index_meta: dict) -> dict:
    p = unit.provenance
    return {
        "document_id": p.document_id,
        "page": p.page,
        "unit_id": p.unit_id,
        "type": unit.type,
        "search_text": unit.search_text,
        "artefact_path": unit.artefact_path,
        "bbox": list(p.bbox) if p.bbox else None,
        "source_path": p.source_path,
        "table": unit.table.model_dump() if unit.table else None,
        "text": unit.text,
        "meta": unit.meta,
        **index_meta,
    }


def unit_from_payload(payload: dict) -> Unit:
    return Unit(
        type=payload["type"],
        search_text=payload["search_text"],
        artefact_path=payload.get("artefact_path"),
        table=TableData(**payload["table"]) if payload.get("table") else None,
        text=payload.get("text"),
        provenance={
            "document_id": payload.get("document_id"),
            "page": payload.get("page"),
            "unit_id": payload.get("unit_id"),
            "bbox": tuple(payload["bbox"]) if payload.get("bbox") else None,
            "source_path": payload.get("source_path"),
        },
        meta=payload.get("meta") or {},
    )


def _screen(units: list[Unit], vectors: list[list[float]], dims: int | None) -> tuple[list[tuple[Unit, list[float]]], UpsertResult]:
    """The provenance fence. Splits a batch into writable pairs and logged rejections."""
    if len(units) != len(vectors):
        raise ValueError(f"upsert got {len(units)} units but {len(vectors)} vectors")
    if dims is None:
        raise ConfigError("vector store has no collection; call reset(dims) before upsert",
                          fix="Run build_index.py with --reset.")
    result = UpsertResult()
    ok: list[tuple[Unit, list[float]]] = []
    seen: set[str] = set()
    for unit, vec in zip(units, vectors):
        vec = [float(x) for x in vec]
        reason = provenance_problem(unit) or _vector_problem(vec, dims)
        if reason is None and unit.provenance.unit_id in seen:
            reason = "duplicate unit_id in the same batch"
        if reason:
            rej = RejectedUnit(unit_id=unit.provenance.unit_id, source=_source(unit), reason=reason)
            log.warning("store rejected unit %s (%s): %s", rej.unit_id, rej.source, reason)
            result.rejected.append(rej)
            continue
        seen.add(unit.provenance.unit_id)  # type: ignore[arg-type]
        ok.append((unit, vec))
    return ok, result


def _normalise(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


# ---------------------------------------------------------------------------- in-memory backend

class MemoryStore:
    """Numpy cosine search, persisted to `index_dir` as vectors.npy + units.jsonl + store.json."""

    def __init__(self, index_dir: Path, index_meta: dict | None = None) -> None:
        self.dir = Path(index_dir)
        self.index_meta = index_meta or {}
        self.dims: int | None = None
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._payloads: list[dict] = []
        self._pos: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        meta_path = self.dir / "store.json"
        if not meta_path.exists():
            return
        self.dims = json.loads(meta_path.read_text(encoding="utf-8"))["dims"]
        self._vectors = np.load(self.dir / "vectors.npy")
        with (self.dir / "units.jsonl").open(encoding="utf-8") as f:
            self._payloads = [json.loads(line) for line in f if line.strip()]
        self._pos = {p["unit_id"]: i for i, p in enumerate(self._payloads)}

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "vectors.npy", self._vectors)
        with (self.dir / "units.jsonl").open("w", encoding="utf-8") as f:
            for p in self._payloads:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        (self.dir / "store.json").write_text(json.dumps({"dims": self.dims, **self.index_meta}), encoding="utf-8")

    def reset(self, dims: int) -> None:
        self.dims = dims
        self._vectors = np.zeros((0, dims), dtype=np.float32)
        self._payloads = []
        self._pos = {}
        self._save()

    def upsert(self, units: list[Unit], vectors: list[list[float]]) -> UpsertResult:
        ok, result = _screen(units, vectors, self.dims)
        for unit, vec in ok:
            payload = unit_to_payload(unit, self.index_meta)
            row = _normalise(vec)
            uid = unit.provenance.unit_id
            if uid in self._pos:
                i = self._pos[uid]
                self._vectors[i] = row
                self._payloads[i] = payload
            else:
                self._pos[uid] = len(self._payloads)
                self._payloads.append(payload)
                self._vectors = np.vstack([self._vectors, row[None, :]])
            result.accepted.append(uid)  # type: ignore[arg-type]
        if ok:
            self._save()
        return result

    def search(self, vector: list[float], k: int, type_filter: UnitType | None = None) -> list[Hit]:
        if not self._payloads or k <= 0:
            return []
        candidates = np.arange(len(self._payloads))
        if type_filter is not None:
            candidates = np.array([i for i, p in enumerate(self._payloads) if p["type"] == type_filter], dtype=int)
            if candidates.size == 0:
                return []
        scores = self._vectors[candidates] @ _normalise(vector)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(unit=unit_from_payload(self._payloads[candidates[j]]), score=float(scores[j]), rank=r)
                for r, j in enumerate(order, start=1)]

    def get(self, unit_id: str) -> Unit | None:
        i = self._pos.get(unit_id)
        return unit_from_payload(self._payloads[i]) if i is not None else None

    def count_by_type(self) -> dict[str, int]:
        counts = {t: 0 for t in UNIT_TYPES}
        for p in self._payloads:
            counts[p["type"]] += 1
        return counts

    def list_ids(self) -> list[str]:
        return list(self._pos)

    def all_units(self) -> list[Unit]:
        return [unit_from_payload(p) for p in self._payloads]

    def describe(self) -> str:
        return f"memory @ {self.dir}, {len(self._payloads)} units"


# ---------------------------------------------------------------------------- Qdrant backend

class QdrantStore:
    """Cosine distance; the type filter runs inside the Qdrant query as a payload filter."""

    def __init__(self, collection: str, *, url: str | None = None, client: Any | None = None,
                 index_meta: dict | None = None) -> None:
        from qdrant_client import QdrantClient

        self.collection = collection
        self.url = url
        self.index_meta = index_meta or {}
        self.client = client or QdrantClient(url=url, timeout=10, check_compatibility=False)
        self.dims: int | None = None
        if self.client.collection_exists(collection):
            info = self.client.get_collection(collection)
            self.dims = info.config.params.vectors.size  # type: ignore[union-attr]

    def reset(self, dims: int) -> None:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=VectorParams(size=dims, distance=Distance.COSINE))
        for field in _PAYLOAD_INDEX_FIELDS:
            self.client.create_payload_index(self.collection, field_name=field,
                                             field_schema=PayloadSchemaType.KEYWORD)
        self.dims = dims

    def upsert(self, units: list[Unit], vectors: list[list[float]]) -> UpsertResult:
        from qdrant_client.models import PointStruct

        ok, result = _screen(units, vectors, self.dims)
        if ok:
            points = [PointStruct(id=point_id(u.provenance.unit_id), vector=v,  # type: ignore[arg-type]
                                  payload=unit_to_payload(u, self.index_meta)) for u, v in ok]
            self.client.upsert(self.collection, points=points, wait=True)
            result.accepted.extend(u.provenance.unit_id for u, _ in ok)  # type: ignore[misc]
        return result

    @staticmethod
    def _type_filter(type_filter: str | None) -> Any:
        if type_filter is None:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        return Filter(must=[FieldCondition(key="type", match=MatchValue(value=type_filter))])

    def search(self, vector: list[float], k: int, type_filter: UnitType | None = None) -> list[Hit]:
        if self.dims is None or k <= 0:
            return []
        res = self.client.query_points(self.collection, query=list(vector), limit=k,
                                       query_filter=self._type_filter(type_filter), with_payload=True)
        return [Hit(unit=unit_from_payload(pt.payload), score=float(pt.score), rank=r)
                for r, pt in enumerate(res.points, start=1)]

    def get(self, unit_id: str) -> Unit | None:
        if self.dims is None:
            return None
        pts = self.client.retrieve(self.collection, ids=[point_id(unit_id)], with_payload=True)
        return unit_from_payload(pts[0].payload) if pts else None

    def count_by_type(self) -> dict[str, int]:
        if self.dims is None:
            return {t: 0 for t in UNIT_TYPES}
        return {t: self.client.count(self.collection, count_filter=self._type_filter(t), exact=True).count
                for t in UNIT_TYPES}

    def list_ids(self) -> list[str]:
        if self.dims is None:
            return []
        ids, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset,
                                                with_payload=["unit_id"], with_vectors=False)
            ids += [p.payload["unit_id"] for p in points]
            if offset is None:
                return ids

    def all_units(self) -> list[Unit]:
        if self.dims is None:
            return []
        units, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset,
                                                with_payload=True, with_vectors=False)
            units += [unit_from_payload(p.payload) for p in points]
            if offset is None:
                return sorted(units, key=lambda u: u.provenance.unit_id or "")

    def describe(self) -> str:
        total = sum(self.count_by_type().values())
        return f"qdrant @ {self.url or 'local'}, collection {self.collection}, {total} units"


# ---------------------------------------------------------------------------- factory

def index_meta_from_settings(settings: Settings) -> dict:
    return {"embed_model": settings.embed_model, "embed_dims": settings.embed_dimensions,
            "figure_index_mode": settings.figure_index_mode}


def make_store(settings: Settings, *, backend: str | None = None) -> MemoryStore | QdrantStore:
    backend = backend or settings.vector_backend
    meta = index_meta_from_settings(settings)
    if backend == "memory":
        return MemoryStore(settings.data_dir / "index", index_meta=meta)
    if backend == "qdrant":
        try:
            return QdrantStore(settings.qdrant_collection, url=settings.qdrant_url, index_meta=meta)
        except Exception as e:
            raise ConfigError(f"cannot reach Qdrant at {settings.qdrant_url}: {type(e).__name__}: {e}",
                              fix="Start Qdrant with `docker compose up -d qdrant`, or set VECTOR_BACKEND=memory.")
    raise ConfigError(f"unknown VECTOR_BACKEND {backend!r}", fix="Use qdrant or memory.")
