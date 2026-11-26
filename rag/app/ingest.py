"""Corpus loaders. Each returns Units (search text filled in later by enrich) plus visible rejections.

Tier A: EnginuityTask2Loader (pre-extracted figures and TSV tables; provenance from the committed page map).
The PDF loader (Tier B: page router, OCR gate, region extraction) arrives in a later phase.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .config import RAG_DIR, Settings
from .schemas import Provenance, RejectedUnit, TableData, Unit, make_unit_id

ENGINUITY_T2_MAPPING = RAG_DIR / "eval" / "enginuity_t2_pages.json"
ENGINUITY_T2_DIR = Path("raw") / "enginuity" / "task-2-question-answering"


@dataclass
class IngestResult:
    corpus: str
    units: list[Unit] = field(default_factory=list)
    rejected: list[RejectedUnit] = field(default_factory=list)
    pages_by_class: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    ocr: dict = field(default_factory=lambda: {"pages_ocrd": 0, "pages_failed": 0})
    stats: dict = field(default_factory=dict)


def safe_name(unit_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", unit_id)


def _rel(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


# ---------------------------------------------------------------------------- TSV parsing

def _split_row(line: str, ncols: int, columns: list[str]) -> tuple[list[str], bool, bool]:
    """Split one TSV row into `ncols` cells. Returns (cells, repaired, still_malformed).

    Some extracted rows use runs of spaces where tabs belong, e.g. `16  79031   GASKET  1`.
    """
    cells = line.split("\t")
    if len(cells) == ncols:
        return [c.strip() for c in cells], False, False
    tokens = [t.strip() for t in re.split(r"\t| {2,}", line)]
    if len(tokens) > ncols:
        tokens = [t for t in tokens if t] if len([t for t in tokens if t]) <= ncols else tokens
    if len(tokens) < ncols and len(tokens) >= 2 and " " in tokens[1]:
        part, rest = tokens[1].split(" ", 1)  # part number glued to the description by one space
        tokens = [tokens[0], part, rest.strip(), *tokens[2:]]
    lowered = [c.lower() for c in columns]
    if len(tokens) == ncols - 1 and lowered[-2:] == ["uoc", "quantity"] and tokens[-1].strip().isdigit():
        tokens = [*tokens[:-1], "", tokens[-1]]  # blank unit-of-issue column
    if len(tokens) == ncols:
        return tokens, True, False
    padded = (tokens + [""] * ncols)[:ncols] if len(tokens) < ncols else tokens[: ncols - 1] + [" ".join(tokens[ncols - 1:])]
    return padded, True, True


def parse_tsv(path: Path) -> tuple[TableData, int, list[str]]:
    """Parse a TSV into TableData. Returns (table, rows_repaired, warnings)."""
    lines = [l.rstrip("\r\n") for l in path.read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l.strip()]
    if not lines:
        return TableData(columns=[], rows=[]), 0, ["empty file"]
    columns = [c.strip() for c in lines[0].split("\t")]
    rows, repaired, warnings = [], 0, []
    for n, line in enumerate(lines[1:], start=2):
        cells, was_repaired, malformed = _split_row(line, len(columns), columns)
        repaired += was_repaired
        if malformed:
            warnings.append(f"line {n}: could not split into {len(columns)} cells: {line!r}")
        rows.append(cells)
    return TableData(columns=columns, rows=rows), repaired, warnings


# ---------------------------------------------------------------------------- Tier A loader

def enginuity_t2_unit_ids(mapping: dict) -> dict[str, str]:
    """Source stem (e.g. `figure_01`, `table_01_1`) -> unit id. Shared by the loader and the gold builder."""
    counters: dict[tuple[str, int, str], int] = defaultdict(int)
    ids: dict[str, str] = {}
    for utype, section in (("figure", "figures"), ("table", "tables")):
        for stem in sorted(mapping.get(section, {})):
            m = mapping[section][stem]
            if not m.get("page"):
                continue
            key = (m["document_id"], m["page"], utype)
            counters[key] += 1
            ids[stem] = make_unit_id(m["document_id"], m["page"], utype, counters[key])
    return ids


class EnginuityTask2Loader:
    corpus_id = "enginuity-t2"

    def __init__(self, settings: Settings, mapping_path: Path = ENGINUITY_T2_MAPPING,
                 source_dir: Path | None = None) -> None:
        self.s = settings
        self.mapping_path = mapping_path
        self.src = source_dir or (settings.data_dir / ENGINUITY_T2_DIR)

    def load(self) -> IngestResult:
        res = IngestResult(corpus=self.corpus_id)
        res.notes.append("pre-extracted figures and tables: no page routing or OCR applies to this corpus")
        if not self.mapping_path.exists():
            raise FileNotFoundError(f"page map {self.mapping_path} missing: run scripts/map_enginuity_pages.py")
        if not self.src.exists():
            raise FileNotFoundError(f"{self.src} missing: run scripts/download_data.py --tiers A")
        mapping = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        qa = json.loads((self.src / "qa_dataset.json").read_text(encoding="utf-8"))
        links: dict[str, list[str]] = {}
        for rec in qa:
            links.setdefault(Path(rec["figure"]).stem, sorted(Path(t).stem for t in rec["tsv"]))

        data_dir = self.s.data_dir
        fig_dir = data_dir / "artefacts" / "figures"
        tab_dir = data_dir / "artefacts" / "tables"
        fig_dir.mkdir(parents=True, exist_ok=True)
        tab_dir.mkdir(parents=True, exist_ok=True)
        ids = enginuity_t2_unit_ids(mapping)

        figure_units: dict[str, Unit] = {}
        for path in sorted(p for p in (self.src / "figures").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
            stem = path.stem
            m = mapping["figures"].get(stem)
            if not m or not m.get("page"):
                res.rejected.append(RejectedUnit(source=_rel(path, data_dir), reason="no page mapping for figure"))
                continue
            uid = ids[stem]
            dest = fig_dir / f"{safe_name(uid)}{path.suffix.lower()}"
            shutil.copy2(path, dest)
            with Image.open(path) as im:
                size = list(im.size)
            figure_units[stem] = Unit(
                type="figure", search_text="", artefact_path=_rel(dest, data_dir),
                provenance=Provenance(document_id=m["document_id"], page=m["page"], unit_id=uid,
                                      source_path=_rel(path, data_dir)),
                meta={"source_item": f"{self.corpus_id}/{stem}", "manual_title": m.get("manual_title"),
                      "figure_number": m.get("figure_number"), "image_size": size, "linked_unit_ids": []},
            )

        table_units: dict[str, Unit] = {}
        figure_number_of_table = {t: mapping["figures"][f].get("figure_number")
                                  for f, ts in links.items() if f in mapping["figures"] for t in ts}
        for path in sorted((self.src / "table_data").glob("*.tsv")):
            stem = path.stem
            m = mapping["tables"].get(stem)
            if not m or not m.get("page"):
                res.rejected.append(RejectedUnit(source=_rel(path, data_dir), reason="no page mapping for table"))
                continue
            table, repaired, warnings = parse_tsv(path)
            if not table.rows:
                res.rejected.append(RejectedUnit(source=_rel(path, data_dir), reason="table has no rows"))
                continue
            fig_no = figure_number_of_table.get(stem)
            table.caption = f"Repair parts list, Figure {fig_no}" if fig_no else "Repair parts list"
            uid = ids[stem]
            dest = tab_dir / f"{safe_name(uid)}.json"
            dest.write_text(table.model_dump_json(indent=2), encoding="utf-8")
            image = self.src / "tables" / f"{stem}.png"
            table_units[stem] = Unit(
                type="table", search_text="", artefact_path=_rel(dest, data_dir), table=table,
                provenance=Provenance(document_id=m["document_id"], page=m["page"], unit_id=uid,
                                      source_path=_rel(path, data_dir)),
                meta={"source_item": f"{self.corpus_id}/{stem}", "figure_number": fig_no,
                      "section": "Section II. Repair Parts List",
                      "table_image": _rel(image, data_dir) if image.exists() else None,
                      "rows_repaired": repaired, "parse_warnings": warnings, "linked_unit_ids": []},
            )

        for fig_stem, table_stems in links.items():
            if fig_stem not in figure_units:
                continue
            for t in table_stems:
                if t in table_units:
                    figure_units[fig_stem].meta["linked_unit_ids"].append(table_units[t].provenance.unit_id)
                    table_units[t].meta["linked_unit_ids"].append(figure_units[fig_stem].provenance.unit_id)

        res.units = list(figure_units.values()) + list(table_units.values())
        return res


LOADERS = {"enginuity-t2": EnginuityTask2Loader}


def parse_page_range(spec: str | None) -> range | None:
    """'28-60' -> range(28, 61); '15' -> range(15, 16); None/'' -> None (all pages)."""
    if not spec:
        return None
    lo, _, hi = spec.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def load_corpus(name: str, settings: Settings) -> IngestResult:
    """`enginuity-t2`, or `pdf:<stem>[:<pages>]` for any PDF under DATA_DIR/raw (e.g. `pdf:data-7:28-60`)."""
    if name.startswith("pdf:"):
        from .pdf_loader import PdfLoader, find_pdf

        _, stem, *rest = name.split(":")
        return PdfLoader(settings, find_pdf(settings, stem), pages=parse_page_range(rest[0] if rest else None),
                         corpus=name).load()
    if name not in LOADERS:
        raise ValueError(f"unknown corpus {name!r}; available: {', '.join(LOADERS)}, pdf:<name>[:<pages>]")
    return LOADERS[name](settings).load()
