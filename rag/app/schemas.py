"""Data model: the Unit (what we search vs. what we return, tied by provenance) and store types."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

UnitType = Literal["text", "figure", "table"]
UNIT_TYPES: tuple[str, ...] = ("text", "figure", "table")


def make_unit_id(document_id: str, page: int, unit_type: str, index: int) -> str:
    """Deterministic id: `{document_id}:p{page:04d}:{type}:{index:03d}`, e.g. `data-2:p0028:figure:001`."""
    return f"{document_id}:p{page:04d}:{unit_type}:{index:03d}"


class Provenance(BaseModel):
    # Optional at the type level so unsourced units can be represented and then refused by the store.
    document_id: str | None
    page: int | None  # 1-based; None = unsourced
    unit_id: str | None
    bbox: tuple[float, float, float, float] | None = None  # PDF points x0, y0, x1, y1
    source_path: str | None = None  # original file, relative to DATA_DIR


class TableData(BaseModel):
    columns: list[str]
    rows: list[list[str]]
    caption: str | None = None


class Unit(BaseModel):
    type: UnitType
    search_text: str  # what we EMBED
    artefact_path: str | None = None  # figure image / table JSON / text JSON, relative to DATA_DIR
    table: TableData | None = None
    text: str | None = None
    provenance: Provenance
    meta: dict = Field(default_factory=dict)

    @property
    def unit_id(self) -> str | None:
        return self.provenance.unit_id

    @property
    def is_sourced(self) -> bool:
        return self.provenance.page is not None


def citation_label(p: Provenance) -> str:
    page = f"p.{p.page}" if p.page is not None else "no page"
    return f"{p.document_id or 'unknown document'} › {page} › {p.unit_id or 'no id'}"


class Hit(BaseModel):
    unit: Unit
    score: float
    rank: int  # 1-based
    fused: bool = False  # score is a hybrid (RRF) score, not a cosine
    dense_score: float | None = None  # cosine when fused (None if only BM25 found the unit)

    @property
    def citation(self) -> str:
        return citation_label(self.unit.provenance)

    @property
    def similarity(self) -> float | None:
        """Cosine similarity for the abstention floor: the dense score when fused, else the score itself."""
        return self.dense_score if self.fused else self.score


class RejectedUnit(BaseModel):
    unit_id: str | None = None
    source: str | None = None
    reason: str


class UpsertResult(BaseModel):
    accepted: list[str] = Field(default_factory=list)  # unit ids written
    rejected: list[RejectedUnit] = Field(default_factory=list)


# ---------------------------------------------------------------------------- API (mirrored in web/lib/types.ts)

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=50)
    type_filter: UnitType | None = None
    generate: bool = True

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question is blank")
        return v


class SourceItem(BaseModel):
    rank: int
    unit_id: str | None
    type: UnitType
    score: float
    document_id: str | None
    page: int | None
    label: str
    snippet: str
    cited: bool = False
    sourced: bool


class Citation(BaseModel):
    document_id: str
    page: int
    unit_id: str
    label: str


class Artefact(BaseModel):
    unit_id: str
    type: UnitType
    url: str | None = None
    table: TableData | None = None
    text: str | None = None


class QueryResponse(BaseModel):
    status: Literal["answered", "abstained", "retrieved"]
    answer_type: UnitType | None = None
    answer_text: str | None = None
    artefact: Artefact | None = None
    citation: Citation | None = None
    sources: list[SourceItem]
    abstain_reason: str | None = None
    timings_ms: dict[str, int]
    model_calls: int
    models_used: dict[str, str]
    meta: dict = Field(default_factory=dict)


def source_item(hit: Hit, cited: bool = False) -> SourceItem:
    p = hit.unit.provenance
    return SourceItem(rank=hit.rank, unit_id=p.unit_id, type=hit.unit.type, score=round(hit.score, 4),
                      document_id=p.document_id, page=p.page, label=citation_label(p),
                      snippet=" ".join(hit.unit.search_text.split())[:200], cited=cited,
                      sourced=hit.unit.is_sourced)
