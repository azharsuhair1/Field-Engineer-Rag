"""BM25 keyword search and weighted reciprocal-rank fusion with dense results (HYBRID_BM25 switch).

Part numbers such as MS35338-44 or 5310-00-881-0944 are kept as whole tokens (and their pieces), because
exact identifiers are exactly what dense embeddings tend to blur.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .schemas import Hit, Unit, UnitType

RRF_K = 60  # standard reciprocal-rank-fusion constant
_TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        tokens.append(tok)
        if re.search(r"[-./]", tok):
            tokens += [p for p in re.split(r"[-./]", tok) if p]
    return tokens


class BM25Index:
    def __init__(self, units: list[Unit]) -> None:
        self.units = units
        corpus = [tokenize(u.search_text) for u in units]
        self._bm25 = BM25Okapi(corpus) if units else None

    def search(self, query: str, k: int, type_filter: UnitType | None = None) -> list[tuple[Unit, float]]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(self.units)), key=lambda i: (-scores[i], i))
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if type_filter is not None and self.units[i].type != type_filter:
                continue
            out.append((self.units[i], float(scores[i])))
            if len(out) >= k:
                break
        return out


def fuse(dense: list[Hit], keyword: list[tuple[Unit, float]], weight: float, k: int) -> list[Hit]:
    """Weighted RRF: score = (1-w)/(60+rank_dense) + w/(60+rank_bm25). Rank-based, so scales don't matter.

    Hit.score becomes the fused score; Hit.dense_score keeps the cosine (None if only BM25 found it).
    """
    fused: dict[str, float] = {}
    units: dict[str, Unit] = {}
    dense_scores: dict[str, float] = {}
    for h in dense:
        uid = h.unit.provenance.unit_id or ""
        fused[uid] = fused.get(uid, 0.0) + (1 - weight) / (RRF_K + h.rank)
        units[uid] = h.unit
        dense_scores[uid] = h.score
    for rank, (u, _) in enumerate(keyword, start=1):
        uid = u.provenance.unit_id or ""
        fused[uid] = fused.get(uid, 0.0) + weight / (RRF_K + rank)
        units.setdefault(uid, u)
    order = sorted(fused, key=lambda uid: (-fused[uid], -dense_scores.get(uid, -1.0), uid))[:k]
    return [Hit(unit=units[uid], score=fused[uid], rank=r, fused=True, dense_score=dense_scores.get(uid))
            for r, uid in enumerate(order, start=1)]
