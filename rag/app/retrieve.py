"""Retrieval: embed the query with the index's embedding model, search with an optional type filter."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Settings
from .errors import ConfigError, IndexModelMismatch
from .hybrid import BM25Index, fuse
from .openrouter import OpenRouterClient
from .pipeline import read_report
from .schemas import Hit, UnitType
from .store import MemoryStore, QdrantStore, make_store


@dataclass
class Retrieval:
    hits: list[Hit]
    timings_ms: dict[str, int] = field(default_factory=dict)
    model_calls: int = 0
    mode: str = "dense"
    retries: int = 0


def check_index_matches(settings: Settings, report: dict | None) -> dict:
    """Refuse to query an index built with a different embedding model, dimension or figure mode."""
    if report is None:
        raise ConfigError("no index has been built yet",
                          fix="Run python scripts/build_index.py --corpus enginuity-t2 --reset")
    built = (report.get("embed_model"), report.get("embed_dims"), report.get("figure_index_mode"))
    want_dims = settings.embed_dimensions if settings.embed_dimensions is not None else built[1]
    want = (settings.embed_model, want_dims, settings.figure_index_mode)
    if built != want:
        raise IndexModelMismatch(
            f"index built with {built[0]}/{built[1]}/{built[2]}, config says {want[0]}/{want[1]}/{want[2]}"
            " — run build_index.py --reset",
            fix="Rebuild with python scripts/build_index.py --reset, or restore the previous settings in rag/.env.",
        )
    # Index-time experiment switches: a run must never be credited to a variant the index wasn't built with.
    built_variant = {**DEFAULT_VARIANT, **(report.get("index_variant") or {})}
    want_variant = settings.index_variant()
    diff = {k: (built_variant.get(k), v) for k, v in want_variant.items() if built_variant.get(k) != v}
    if diff:
        desc = ", ".join(f"{k.upper()} index={a} config={b}" for k, (a, b) in diff.items())
        raise IndexModelMismatch(
            f"index was built with a different variant ({desc}) — run build_index.py --reset",
            fix="Rebuild with python scripts/build_index.py --reset, or restore the previous settings in rag/.env.",
        )
    return report


# Reports written before the switches existed were built with the baseline variant.
DEFAULT_VARIANT = {"figure_index_mode": "caption", "figure_search_text": "caption", "figure_linked_table_terms": False}


class Retriever:
    def __init__(self, settings: Settings, *, client: OpenRouterClient | None = None,
                 store: MemoryStore | QdrantStore | None = None) -> None:
        self.s = settings
        self.client = client or OpenRouterClient(settings)
        self._store = store
        self._owns_store = store is None
        self._built_at: str | None = None
        self._bm25_index: BM25Index | None = None
        self._bm25_built_at: str | None = None

    def _store_for(self, report: dict) -> MemoryStore | QdrantStore:
        # A rebuild while the service runs changes built_at; reopen so a memory index is not stale.
        if self._store is None or (self._owns_store and report.get("built_at") != self._built_at):
            self._store = make_store(self.s)
            self._built_at = report.get("built_at")
        return self._store

    def check_index(self) -> dict:
        return check_index_matches(self.s, read_report(self.s))

    def current_store(self) -> MemoryStore | QdrantStore:
        """The store for the current index, without the embedding-model check (artefact lookups, health)."""
        report = read_report(self.s)
        if report is None:
            raise ConfigError("no index has been built yet",
                              fix="Run python scripts/build_index.py --corpus enginuity-t2 --reset")
        return self._store_for(report)

    def retrieve(self, question: str, k: int | None = None, type_filter: UnitType | None = None) -> Retrieval:
        report = self.check_index()
        store = self._store_for(report)
        stats = self.client.stats()
        calls_before, retries_before = stats["total_calls"], stats["total_retries"]
        t0 = time.perf_counter()
        vector = self.client.embed_texts([question], kind="query")[0]
        t1 = time.perf_counter()
        if len(vector) != report["embed_dims"]:
            raise IndexModelMismatch(f"query vector has {len(vector)} dims, index has {report['embed_dims']}",
                                     fix="Rebuild with python scripts/build_index.py --reset.")
        k = k or self.s.top_k
        if self.s.hybrid_bm25:
            dense = store.search(vector, max(k, self.s.hybrid_candidates), type_filter)
            keyword = self._bm25(store, report).search(question, max(k, self.s.hybrid_candidates), type_filter)
            hits = fuse(dense, keyword, self.s.bm25_weight, k)
        else:
            hits = store.search(vector, k, type_filter)
        t2 = time.perf_counter()
        return Retrieval(
            hits=hits,
            timings_ms={"embed": round((t1 - t0) * 1000), "search": round((t2 - t1) * 1000)},
            model_calls=self.client.stats()["total_calls"] - calls_before,
            retries=self.client.stats()["total_retries"] - retries_before,
            mode=f"hybrid (bm25_weight={self.s.bm25_weight})" if self.s.hybrid_bm25 else "dense",
        )

    def _bm25(self, store: MemoryStore | QdrantStore, report: dict) -> BM25Index:
        if self._bm25_index is None or self._bm25_built_at != report.get("built_at"):
            self._bm25_index = BM25Index(store.all_units())
            self._bm25_built_at = report.get("built_at")
        return self._bm25_index
