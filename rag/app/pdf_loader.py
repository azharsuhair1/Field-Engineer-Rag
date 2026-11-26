"""Tier B: PDF loader. Page router, OCR gate with a review queue, and figure / table / text extraction.

Every region carries its page number. Pages that fail the OCR gate are written to DATA_DIR/review_queue
and never indexed.

Page classes (counted in the index report):
  blank    no text, no images, (almost) no drawings: the blank backs of sheets
  scanned  no usable text layer and images cover >= 70% of the page, and no "Figure N." caption
           (a captioned page-filling raster is a diagram, not a scan); or a garbled text layer over a
           page-filling image (the invisible-OCR-layer trap)
  native   >= 200 characters of clean text and images cover < 70% of the page
  mixed    everything else (diagram pages with captions, text plus figures, sparse pages)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import pymupdf
from PIL import Image

from .config import Settings
from .errors import ConfigError
from .ingest import IngestResult, safe_name
from .schemas import Provenance, RejectedUnit, TableData, Unit, make_unit_id

pymupdf.TOOLS.mupdf_display_errors(False)

FIGURE_CAPTION = re.compile(r"\bFig(?:ure|\.)\s*[A-Z]?-?\d+[A-Z]?\b\.?", re.I)
TABLE_CAPTION = re.compile(r"^\s*Table\s+[A-Z]?-?\d+", re.I)
MIN_TEXT_CHARS_NATIVE = 200
MAX_TEXT_CHARS_SCANNED = 50
SCAN_COVERAGE = 0.70
PAGE_FILLING = 0.90
MIN_FIGURE_PX = 100
MIN_FIGURE_PAGE_FRACTION = 0.02
MAX_FIGURE_ASPECT = 6.0
REPEATED_IMAGE_PAGES = 3
CAPTION_DISTANCE_PT = 60
HEADER_FOOTER_BAND = 0.10
CHUNK_WORDS = 350
CHUNK_MAX_WORDS = 450
CHUNK_OVERLAP_WORDS = 40
MIN_CHUNK_WORDS = 8
FIGURE_RENDER_DPI = 200

OcrFn = Callable[[Image.Image], list[tuple[str, float]]]


# ---------------------------------------------------------------------------- text quality

def token_is_garbled(tok: str) -> bool:
    """A token is garbled if under half its characters are letters or digits, or it is a lone symbol.

    The brief's literal "<= 2 characters" rule flags normal English ("of", "to", "No."): a clean,
    93.7%-confidence OCR of data-7 page 15 scored 0.45 under it. Calibrated by eye on data-7.
    """
    tok = tok.strip()
    if not tok:
        return False
    alnum = sum(ch.isalnum() for ch in tok)
    if len(tok) == 1:
        return not tok.isalnum()
    return alnum / len(tok) < 0.5


def garbled_ratio(tokens: list[str]) -> float:
    toks = [t for t in tokens if t.strip()]
    return sum(token_is_garbled(t) for t in toks) / len(toks) if toks else 0.0


def fix_hyphens(s: str) -> str:
    """This manual's text layer doubles hyphens (`5310--00--881--0944`); collapse between word characters."""
    return re.sub(r"(?<=\w)--(?=\w)", "-", s)


def clean_text(s: str) -> str:
    s = fix_hyphens(s)
    s = re.sub(r"(?:\s*\.){4,}", " ", s)  # dot leaders
    return " ".join(s.split())


# ---------------------------------------------------------------------------- page signals + routing

@dataclass
class PageSignals:
    page: int
    chars: int
    n_images: int
    image_coverage: float
    largest_image: float
    drawings: int
    text_garbled: float
    has_figure_caption: bool


def page_signals(page: pymupdf.Page) -> PageSignals:
    area = page.rect.width * page.rect.height
    text = page.get_text()
    images = page.get_image_info()
    rects = [pymupdf.Rect(im["bbox"]) & page.rect for im in images]
    covered = sum(abs(r) for r in rects) / area if area else 0.0
    return PageSignals(
        page=page.number + 1,
        chars=len(re.sub(r"\s", "", text)),
        n_images=len(images),
        image_coverage=round(min(1.0, covered), 3),
        largest_image=round(max((abs(r) for r in rects), default=0.0) / area, 3) if area else 0.0,
        drawings=len(page.get_drawings()),
        text_garbled=round(garbled_ratio(text.split()), 3),
        has_figure_caption=bool(FIGURE_CAPTION.search(text)),
    )


def classify_page(s: PageSignals, max_garbled: float = 0.35) -> str:
    if s.chars == 0 and s.n_images == 0 and s.drawings < 3:
        return "blank"
    no_text_layer = s.chars < MAX_TEXT_CHARS_SCANNED
    if s.image_coverage >= SCAN_COVERAGE and (
        (no_text_layer and not s.has_figure_caption) or (not no_text_layer and s.text_garbled > max_garbled)
    ):
        return "scanned"
    if s.chars >= MIN_TEXT_CHARS_NATIVE and s.text_garbled <= max_garbled and s.image_coverage < SCAN_COVERAGE:
        return "native"
    return "mixed"


# ---------------------------------------------------------------------------- OCR gate

@dataclass
class OcrResult:
    text: str
    words: int
    mean_conf: float
    garbled_ratio: float
    passed: bool


def score_ocr(words: list[tuple[str, float]], min_conf: float, max_garbled: float) -> OcrResult:
    """Score Tesseract word output: mean confidence of words with conf >= 0, plus the garbled ratio."""
    kept = [(w, c) for w, c in words if w.strip() and c >= 0]
    toks = [w for w, _ in kept]
    conf = sum(c for _, c in kept) / len(kept) if kept else 0.0
    g = garbled_ratio(toks)
    passed = bool(kept) and conf >= min_conf and g <= max_garbled
    return OcrResult(text=" ".join(toks), words=len(toks), mean_conf=round(conf, 1), garbled_ratio=round(g, 3),
                     passed=passed)


def tesseract_ocr_fn(settings: Settings) -> OcrFn:
    def run(img: Image.Image) -> list[tuple[str, float]]:
        cmd = settings.resolved_tesseract_cmd
        if not cmd:
            raise ConfigError("Tesseract is not installed or not found, but a scanned page needs OCR.",
                              fix="Install Tesseract (https://github.com/UB-Mannheim/tesseract/wiki) or set "
                                  "TESSERACT_CMD in rag/.env to the full path of tesseract.exe.")
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = cmd
        d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 3")
        return [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if str(w).strip()]

    return run


def render_page(page: pymupdf.Page, dpi: int) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


# ---------------------------------------------------------------------------- headers / footers

def _norm_line(s: str) -> str:
    """Digits -> '#', spaces removed: 'TM 55--2840-241-23P' and 'TM55-2840-241-23P' compare equal."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", "", fix_hyphens(s).lower()))


HEADER_KEY_CHARS = 10
HEADER_EXTRA_CHARS = 8


class HeaderFooter:
    """Lines in the top/bottom band that repeat on more than half of the non-blank pages.

    Lines are compared by a normalised prefix, so variants such as 'TM 55-2840-241-23P' and
    'TM55-2840-241-23P C6' count together; only short lines match, so body text is never removed.
    """

    def __init__(self, keys: set[str]) -> None:
        self.keys = keys

    def __contains__(self, normalised_line: str) -> bool:
        n = normalised_line
        return any(n.startswith(k) and len(n) <= len(k) + HEADER_EXTRA_CHARS for k in self.keys)


def header_footer_lines(doc: pymupdf.Document, pages: list[int]) -> HeaderFooter:
    counts: Counter[str] = Counter()
    non_blank = 0
    for pno in pages:
        page = doc[pno - 1]
        h = page.rect.height
        seen: set[str] = set()
        for b in page.get_text("blocks"):
            if b[6] != 0:
                continue
            if b[3] <= h * HEADER_FOOTER_BAND or b[1] >= h * (1 - HEADER_FOOTER_BAND):
                seen.update(_norm_line(line)[:HEADER_KEY_CHARS] for line in b[4].splitlines() if line.strip())
        if page.get_text().strip():
            non_blank += 1
        counts.update(seen)
    return HeaderFooter({key for key, n in counts.items() if key and non_blank and n / non_blank > 0.5})


# ---------------------------------------------------------------------------- tables

def _merge_close(xs: list[float], tol: float = 3.0) -> list[float]:
    out: list[float] = []
    for x in sorted(xs):
        if not out or x - out[-1] > tol:
            out.append(x)
    return out


def rows_from_words(words: list[tuple], col_ranges: list[tuple[float, float]], anchor_col: int,
                    y_tol: float = 2.5) -> list[list[str]]:
    """Rebuild table rows from positioned words.

    A new row starts when the anchor column (the item number) has a value; lines without one are
    continuations (wrapped descriptions) and are appended to the row above.
    """
    words = [w for w in words if not re.fullmatch(r"\.+", w[4])]
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list[tuple]] = []
    for w in words:
        cy = (w[1] + w[3]) / 2
        if lines and abs(cy - (lines[-1][0][1] + lines[-1][0][3]) / 2) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])

    def col_of(cx: float) -> int:
        for j, (x0, x1) in enumerate(col_ranges):
            if x0 - 1 <= cx <= x1 + 1:
                return j
        return min(range(len(col_ranges)), key=lambda j: min(abs(cx - col_ranges[j][0]), abs(cx - col_ranges[j][1])))

    rows: list[list[str]] = []
    for line in lines:
        cells = [""] * len(col_ranges)
        for w in sorted(line, key=lambda w: w[0]):
            j = col_of((w[0] + w[2]) / 2)
            cells[j] = f"{cells[j]} {w[4]}".strip()
        cells = [clean_text(c) for c in cells]
        if not any(cells):
            continue
        if cells[anchor_col] or not rows:
            rows.append(cells)
        else:
            rows[-1] = [f"{a} {b}".strip() for a, b in zip(rows[-1], cells)]
    return rows


def _lines(cell: str | None) -> int:
    return (cell or "").count("\n") + 1 if cell else 0


def extract_table(page: pymupdf.Page, tab) -> TableData | None:
    ncol = tab.col_count
    col_ranges: list[tuple[float, float]] = []
    for j in range(ncol):
        cells = [r.cells[j] for r in tab.rows if j < len(r.cells) and r.cells[j]]
        if not cells:
            return None
        narrow = min(cells, key=lambda c: c[2] - c[0])  # merged header cells span several columns
        col_ranges.append((narrow[0], narrow[2]))
    raw = tab.extract()
    # Header rows: everything above the first row that packs many values into each cell (a parts list
    # without horizontal rules), or just the first row when every row is ruled.
    head_lines = max((_lines(c) for c in raw[0]), default=1)
    packed = next((i for i, row in enumerate(raw) if i > 0
                   and max((_lines(c) for c in row), default=0) >= max(5, 1.5 * head_lines)), None)
    n_header = packed if packed is not None else 1
    names = []
    for j in range(ncol):
        parts = [raw[i][j] for i in range(n_header) if j < len(raw[i]) and raw[i][j]]
        names.append(clean_text(re.sub(r"\(\w{1,2}\)", " ", " ".join(parts))))
    body_top = tab.rows[n_header].bbox[1] if n_header < len(tab.rows) else tab.rows[0].bbox[3]
    body = pymupdf.Rect(tab.bbox[0], body_top - 0.5, tab.bbox[2], tab.bbox[3])
    words = page.get_text("words", clip=body)
    anchor = next((j for j, n in enumerate(names) if "item" in n.lower()), 0)
    rows = rows_from_words(words, col_ranges, anchor)
    rows = [r for r in rows if sum(bool(c) for c in r) >= 2]
    keep = [j for j in range(ncol) if any(r[j] for r in rows)]  # drop phantom, always-empty columns
    if len(rows) < 2 or len(keep) < 3:
        return None
    return TableData(columns=[names[j] or f"col{j + 1}" for j in keep], rows=[[r[j] for j in keep] for r in rows])


# ---------------------------------------------------------------------------- text chunking

def chunk_blocks(blocks: list[str]) -> list[str]:
    """Group blocks (in reading order) into ~350-word chunks with a small overlap; never split a block
    unless it alone exceeds the maximum."""
    pieces: list[list[str]] = []
    for b in blocks:
        words = b.split()
        while len(words) > CHUNK_MAX_WORDS:
            pieces.append(words[:CHUNK_WORDS])
            words = words[CHUNK_WORDS - CHUNK_OVERLAP_WORDS:]
        if words:
            pieces.append(words)
    chunks: list[list[str]] = []
    current: list[str] = []
    for p in pieces:
        if current and len(current) + len(p) > CHUNK_MAX_WORDS:
            chunks.append(current)
            current = current[-CHUNK_OVERLAP_WORDS:] if len(current) > CHUNK_OVERLAP_WORDS else []
        current = current + p
    if current:
        chunks.append(current)
    return [" ".join(c) for c in chunks if len(c) >= MIN_CHUNK_WORDS]


# ---------------------------------------------------------------------------- the loader

def find_pdf(settings: Settings, stem: str) -> Path:
    matches = sorted((settings.data_dir / "raw").rglob(f"{stem}.pdf"))
    if not matches:
        raise FileNotFoundError(f"{stem}.pdf not found under {settings.data_dir / 'raw'}: run scripts/download_data.py")
    return matches[0]


class PdfLoader:
    def __init__(self, settings: Settings, pdf_path: Path, *, document_id: str | None = None,
                 pages: range | None = None, ocr_fn: OcrFn | None = None, corpus: str | None = None) -> None:
        self.s = settings
        self.path = Path(pdf_path)
        self.doc_id = document_id or self.path.stem
        self.pages = pages
        self.ocr_fn = ocr_fn or tesseract_ocr_fn(settings)
        self.corpus = corpus or f"pdf:{self.doc_id}"

    def _rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.s.data_dir.resolve()).as_posix()

    def load(self) -> IngestResult:
        res = IngestResult(corpus=self.corpus)
        doc = pymupdf.open(self.path)
        page_nos = [p for p in (self.pages or range(1, doc.page_count + 1)) if 1 <= p <= doc.page_count]
        source = self._rel(self.path)
        art = self.s.data_dir / "artefacts"
        for sub in ("figures", "tables", "text"):
            (art / sub).mkdir(parents=True, exist_ok=True)
        queue = self.s.data_dir / "review_queue"

        hf = header_footer_lines(doc, page_nos)
        digests: Counter[str] = Counter()
        for pno in page_nos:
            for im in doc[pno - 1].get_image_info(hashes=True):
                digests[im.get("digest", b"").hex() if isinstance(im.get("digest"), bytes) else str(im.get("digest"))] += 1
        classes: Counter[str] = Counter()
        stats: Counter[str] = Counter()
        figures_by_number: dict[str, list[str]] = defaultdict(list)
        tables_by_figure: dict[str, list[Unit]] = defaultdict(list)
        page_log: list[dict] = []

        for pno in page_nos:
            page = doc[pno - 1]
            sig = page_signals(page)
            cls = classify_page(sig, self.s.ocr_max_garbled)
            classes[cls] += 1
            page_log.append({**asdict(sig), "class": cls})
            counters: Counter[str] = Counter()

            def uid(utype: str) -> str:
                counters[utype] += 1
                return make_unit_id(self.doc_id, pno, utype, counters[utype])

            def prov(unit_id: str, bbox=None) -> Provenance:
                return Provenance(document_id=self.doc_id, page=pno, unit_id=unit_id,
                                  bbox=tuple(round(v, 1) for v in bbox) if bbox else None, source_path=source)

            if cls == "blank":
                continue

            if cls == "scanned":
                ocr = score_ocr(self.ocr_fn(render_page(page, self.s.ocr_dpi)), self.s.ocr_min_conf,
                                self.s.ocr_max_garbled)
                res.ocr["pages_ocrd"] += 1
                if not ocr.passed:
                    res.ocr["pages_failed"] += 1
                    queue.mkdir(parents=True, exist_ok=True)
                    stem = f"{safe_name(self.doc_id)}_p{pno:04d}"
                    page.get_pixmap(dpi=100).save(queue / f"{stem}.png")
                    (queue / f"{stem}.json").write_text(json.dumps({
                        "document_id": self.doc_id, "page": pno, "source_path": source,
                        "mean_conf": ocr.mean_conf, "garbled_ratio": ocr.garbled_ratio, "words": ocr.words,
                        "threshold": {"mean_conf": self.s.ocr_min_conf, "garbled_ratio": self.s.ocr_max_garbled},
                        "text_sample": ocr.text[:500], "image": f"review_queue/{stem}.png",
                    }, indent=2), encoding="utf-8")
                    res.rejected.append(RejectedUnit(
                        source=f"{source} p.{pno}",
                        reason=f"OCR gate failed (mean_conf {ocr.mean_conf}, garbled {ocr.garbled_ratio}); "
                               f"page sent to review_queue/{stem}.json"))
                    continue
                for chunk in chunk_blocks([clean_text(ocr.text)]):
                    self._text_unit(res, uid("text"), prov, chunk, art,
                                    {"ocr": True, "ocr_conf": ocr.mean_conf, "ocr_garbled": ocr.garbled_ratio})
                continue

            area = page.rect.width * page.rect.height
            blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0]
            caption_blocks = [(pymupdf.Rect(b[:4]), clean_text(b[4])) for b in blocks if FIGURE_CAPTION.search(b[4])]

            # tables
            table_rects: list[pymupdf.Rect] = []
            try:
                found = page.find_tables().tables
            except Exception:  # pymupdf can raise on unusual vector content
                found = []
            for tab in found:
                data = extract_table(page, tab)
                if data is None:
                    stats["tables_discarded"] += 1
                    continue
                rect = pymupdf.Rect(tab.bbox)
                table_rects.append(rect)
                above = [clean_text(ln) for b in blocks if b[3] <= rect.y0 + 1
                         for ln in b[4].splitlines() if ln.strip() and _norm_line(ln) not in hf]
                caption = next((t for t in reversed(above) if TABLE_CAPTION.match(t)), None)
                heading = next((t for t in reversed(above) if t.isupper() and len(t.split()) >= 2), None)
                fig_col = next((j for j, n in enumerate(data.columns) if "fig" in n.lower()), None)
                fig_nos = sorted({r[fig_col] for r in data.rows if r[fig_col]}) if fig_col is not None else []
                data.caption = caption or (f"Repair parts list, Figure {fig_nos[0]}" if len(fig_nos) == 1 else None)
                tid = uid("table")
                path = art / "tables" / f"{safe_name(tid)}.json"
                path.write_text(data.model_dump_json(indent=2), encoding="utf-8")
                unit = Unit(type="table", search_text="", artefact_path=self._rel(path), table=data,
                            provenance=prov(tid, tuple(rect)),
                            meta={"section": heading, "figure_numbers": fig_nos, "linked_unit_ids": [],
                                  "page_class": cls, "extractor": "pymupdf.find_tables + word rows"})
                res.units.append(unit)
                for n in fig_nos:
                    tables_by_figure[n].append(unit)

            # figures: embedded rasters
            fig_rects: list[pymupdf.Rect] = []
            for im in page.get_image_info(hashes=True, xrefs=True):
                rect = pymupdf.Rect(im["bbox"]) & page.rect
                frac = abs(rect) / area if area else 0
                dg = im.get("digest")
                key = dg.hex() if isinstance(dg, bytes) else str(dg)
                if im.get("width", 0) < MIN_FIGURE_PX or im.get("height", 0) < MIN_FIGURE_PX \
                        or frac < MIN_FIGURE_PAGE_FRACTION:
                    stats["images_ignored_small"] += 1
                    continue
                if max(rect.width, rect.height) > MAX_FIGURE_ASPECT * max(1.0, min(rect.width, rect.height)):
                    stats["images_ignored_strip"] += 1  # rules, borders, thin strips
                    continue
                if digests[key] > REPEATED_IMAGE_PAGES:
                    stats["images_ignored_repeated"] += 1
                    continue
                if frac >= PAGE_FILLING and not sig.has_figure_caption:
                    stats["images_ignored_scan_background"] += 1
                    continue
                if any(abs(rect & t) > 0.5 * abs(rect) for t in table_rects):
                    continue
                fig_rects.append(rect)
            # figures: vector drawings (diagrams drawn as paths, not rasters)
            if sig.drawings >= 50 and hasattr(page, "cluster_drawings"):
                for rect in page.cluster_drawings():
                    rect = pymupdf.Rect(rect)
                    if abs(rect) / area >= 0.10 and not any(abs(rect & t) > 0.5 * abs(rect) for t in table_rects) \
                            and not any(abs(rect & f) > 0.5 * abs(rect) for f in fig_rects):
                        fig_rects.append(rect)
                        stats["vector_figures"] += 1
            for rect in fig_rects:
                fid = uid("figure")
                cap = self._nearest_caption(rect, caption_blocks, len(fig_rects))
                path = art / "figures" / f"{safe_name(fid)}.png"
                page.get_pixmap(dpi=FIGURE_RENDER_DPI, clip=rect).save(path)
                num = re.search(r"Fig(?:ure|\.)\s*([A-Z]?-?\d+[A-Z]?)", cap or "", re.I)
                res.units.append(Unit(
                    type="figure", search_text="", artefact_path=self._rel(path), provenance=prov(fid, tuple(rect)),
                    meta={"manual_title": cap, "figure_number": num.group(1) if num else None,
                          "linked_unit_ids": [], "page_class": cls}))
                if num:
                    figures_by_number[num.group(1)].append(fid)

            # text blocks (outside tables and figures, without headers/footers)
            text_blocks = []
            for b in blocks:
                r = pymupdf.Rect(b[:4])
                if any(abs(r & t) > 0.5 * abs(r) for t in table_rects + fig_rects if abs(r) > 0):
                    continue
                lines = [ln for ln in b[4].splitlines() if ln.strip() and _norm_line(ln) not in hf]
                if lines:
                    text_blocks.append(clean_text(" ".join(lines)))
            for chunk in chunk_blocks(text_blocks):
                self._text_unit(res, uid("text"), prov, chunk, art, {"page_class": cls})

        # link parts-list tables to the figure they list (FIG. NO. column)
        for num, tables in tables_by_figure.items():
            for t in tables:
                t.meta["linked_unit_ids"] = list(figures_by_number.get(num, []))
        for u in res.units:
            if u.type == "figure" and u.meta.get("figure_number"):
                u.meta["linked_unit_ids"] = [t.provenance.unit_id for t in tables_by_figure.get(u.meta["figure_number"], [])]

        res.pages_by_class = dict(classes)
        res.stats = {**dict(stats), "pages": len(page_nos)}
        res.notes.append(f"{self.doc_id}: {len(page_nos)} pages routed {dict(classes)}")
        (self.s.data_dir / "routing").mkdir(parents=True, exist_ok=True)
        (self.s.data_dir / "routing" / f"{safe_name(self.doc_id)}_pages.json").write_text(
            json.dumps(page_log, indent=1), encoding="utf-8")
        return res

    @staticmethod
    def _nearest_caption(rect: pymupdf.Rect, captions: list[tuple[pymupdf.Rect, str]], n_figures: int) -> str | None:
        best, best_d = None, None
        for crect, text in captions:
            d = max(crect.y0 - rect.y1, rect.y0 - crect.y1, 0)
            if best_d is None or d < best_d:
                best, best_d = text, d
        if best is not None and (best_d <= CAPTION_DISTANCE_PT or (n_figures == 1 and len(captions) == 1)):
            m = FIGURE_CAPTION.search(best)
            return best[m.start():] if m else best
        return None

    def _text_unit(self, res: IngestResult, tid: str, prov, text: str, art: Path, meta: dict) -> None:
        path = art / "text" / f"{safe_name(tid)}.json"
        path.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
        res.units.append(Unit(type="text", search_text="", text=text, artefact_path=self._rel(path),
                              provenance=prov(tid), meta=meta))
