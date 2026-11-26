"""Enrichment: figure captions (vision model, cached), table linearisation, and rejection of unenrichable units."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ConfigError, UpstreamModelError
from .openrouter import OpenRouterClient
from .schemas import RejectedUnit, TableData, Unit

CAPTION_PROMPT_VERSION = "v1"
CAPTION_PROMPT_V1 = """You are indexing a figure from a technical maintenance manual so engineers can find it by text search.
In about 100 words, state:
1. The system, assembly or component shown (use the manual's own terms).
2. Every visible label and title, verbatim.
3. Every callout/index number and part number visible, verbatim.
4. What the figure is for (e.g. exploded parts view, wiring diagram, procedure step).
Do not speculate beyond what is visible. Plain text, no preamble."""

MIN_CAPTION_WORDS = 15
_GENERIC = re.compile(r"^\s*(a|an|this|the)\s+(technical\s+)?(diagram|image|figure|drawing|illustration)\b", re.I)


@dataclass
class EnrichResult:
    units: list[Unit] = field(default_factory=list)
    rejected: list[RejectedUnit] = field(default_factory=list)


def caption_problem(text: str | None) -> str | None:
    """Why a caption is unusable for retrieval, or None if it is fine."""
    if not text or not text.strip():
        return "empty caption"
    words = text.split()
    if len(words) < MIN_CAPTION_WORDS:
        return f"caption too short ({len(words)} words, minimum {MIN_CAPTION_WORDS})"
    has_specifics = bool(re.search(r"\d", text)) or bool(re.search(r"\b[A-Z]{2,}[A-Z0-9-]*\b", text))
    if _GENERIC.match(text) and not has_specifics:
        return "generic caption with no labels or part numbers"
    return None


def _norm_ws(s: str) -> str:
    return " ".join(str(s).split())


def linearise_table(table: TableData, document_id: str, page: int, section: str | None = None) -> str:
    """Search copy of a table. The structured TableData stays untouched."""
    cols = [_norm_ws(c).replace("_", " ").upper() for c in table.columns]
    head = [f"Table: {_norm_ws(table.caption or 'untitled')}"]
    if section:
        head.append(f"Section: {_norm_ws(section)}")
    head.append(f"Source: {document_id} p.{page}")
    lines = [" | ".join(head), "Columns: " + " | ".join(cols)]
    for i, row in enumerate(table.rows, start=1):
        pairs = [f"{col}={_norm_ws(val)}" for col, val in zip(cols, row) if _norm_ws(val)]
        lines.append(f"Row {i}: " + "; ".join(pairs))
    return "\n".join(lines)


def search_text_without_model(unit: Unit) -> str | None:
    """Search text for units that need no model call (tables, text); None for figures."""
    if unit.type == "table" and unit.table and unit.table.rows:
        return linearise_table(unit.table, unit.provenance.document_id or "?", unit.provenance.page or 0,
                               unit.meta.get("section"))
    if unit.type == "text" and (unit.text or "").strip():
        return _norm_ws(unit.text)
    return None


def _reject(unit: Unit, reason: str) -> RejectedUnit:
    return RejectedUnit(unit_id=unit.provenance.unit_id,
                        source=unit.provenance.source_path or unit.meta.get("source_item"), reason=reason)


@dataclass(frozen=True)
class FigureVariant:
    """How figure search text is built. Baseline = caption only (D3a). Each field is one experiment switch."""

    index_mode: str = "caption"  # "image": the vector comes from the image itself, no caption call
    search_text: str = "caption"  # "caption" | "title" (no-caption ablation) | "caption+title"
    linked_table_terms: bool = False

    @classmethod
    def from_settings(cls, settings) -> "FigureVariant":
        return cls(settings.figure_index_mode, settings.figure_search_text, settings.figure_linked_table_terms)

    @property
    def needs_caption(self) -> bool:
        return self.index_mode == "caption" and self.search_text in ("caption", "caption+title")


# Columns that carry no identifying terms: item/callout numbers, quantities, unit of issue, source codes.
_SKIP_COLUMN = re.compile(r"item|qty|quan|uoc|u/?m\b|unit|smr|cage|fscm|fig|illus|index|^no\.?$", re.I)
MAX_LINKED_TERMS = 120


def linked_table_terms(figure: Unit, tables_by_id: dict[str, Unit]) -> str:
    """Part numbers and names from the figure's linked parts list(s), deduplicated, in table order."""
    seen: dict[str, None] = {}
    for tid in figure.meta.get("linked_unit_ids") or []:
        t = tables_by_id.get(tid)
        if t is None or t.table is None:
            continue
        keep = [i for i, c in enumerate(t.table.columns) if not _SKIP_COLUMN.search(_norm_ws(c).replace("_", " "))]
        for row in t.table.rows:
            for i in keep:
                term = _norm_ws(row[i]) if i < len(row) else ""
                if len(term) > 1:
                    seen.setdefault(term, None)
    return "; ".join(list(seen)[:MAX_LINKED_TERMS])


def figure_search_text(figure: Unit, caption: str | None, variant: FigureVariant,
                       tables_by_id: dict[str, Unit]) -> str:
    """Compose a figure's search text for the chosen variant ('' when nothing usable)."""
    title = _norm_ws(figure.meta.get("manual_title") or "")
    if variant.index_mode == "image":
        parts = [title or "[figure image, embedded directly]"]  # display/BM25 only; the vector is the image's
    elif variant.search_text == "title":
        parts = [title]
    elif variant.search_text == "caption+title":
        parts = [title, caption or ""]
    else:
        parts = [caption or ""]
    if variant.linked_table_terms:
        terms = linked_table_terms(figure, tables_by_id)
        if terms:
            parts.append("Parts: " + terms)
    return "\n".join(p.strip() for p in parts if p and p.strip())


def enrich_units(units: list[Unit], client: OpenRouterClient | None, data_dir: Path,
                 variant: FigureVariant | None = None) -> EnrichResult:
    """Fill `search_text` for every unit; reject (visibly) any unit that cannot be made retrievable.

    Only figures cost a model call (cost lever: never caption whole pages or tables), and only when the
    variant uses captions.
    """
    variant = variant or FigureVariant()
    out = EnrichResult()
    tables_by_id = {u.provenance.unit_id: u for u in units if u.type == "table" and u.provenance.unit_id}
    for unit in units:
        u = unit.model_copy(deep=True)
        if u.type == "figure":
            if not u.artefact_path:
                out.rejected.append(_reject(u, "figure has no artefact image"))
                continue
            caption = None
            if variant.needs_caption:
                if client is None:
                    raise ConfigError("figure units need a model client for captioning")
                try:
                    cap = client.caption_image(data_dir / u.artefact_path, CAPTION_PROMPT_V1, CAPTION_PROMPT_VERSION)
                except UpstreamModelError as e:
                    out.rejected.append(_reject(u, f"captioning failed: {e.message}"))
                    continue
                problem = caption_problem(cap.text)
                if problem:
                    out.rejected.append(_reject(u, problem))
                    continue
                caption = cap.text.strip()
                u.meta.update(caption=caption, caption_model=cap.model,
                              caption_prompt_version=CAPTION_PROMPT_VERSION)
            u.search_text = figure_search_text(u, caption, variant, tables_by_id)
            u.meta["figure_variant"] = {"index_mode": variant.index_mode, "search_text": variant.search_text,
                                        "linked_table_terms": variant.linked_table_terms}
            if not u.search_text.strip() and variant.index_mode != "image":
                out.rejected.append(_reject(u, f"no usable search text for figure variant '{variant.search_text}'"
                                               " (no manual title)"))
                continue
        else:
            text = search_text_without_model(u)
            if text is None:
                reason = "table has no structured rows" if u.type == "table" else "text unit is empty"
                out.rejected.append(_reject(u, reason))
                continue
            u.search_text = text
        if not u.search_text.strip() and not (u.type == "figure" and variant.index_mode == "image"):
            out.rejected.append(_reject(u, "no usable search text"))
            continue
        out.units.append(u)
    return out
