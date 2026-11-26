"""PDF routing, OCR gate and extraction on a synthetic PDF built with PyMuPDF. No Tesseract, no network:
OCR is a fake function returning canned (word, confidence) pairs."""

import io
import json

import pymupdf
import pytest
from PIL import Image, ImageDraw

from app.ingest import parse_page_range
from app.pdf_loader import (PageSignals, PdfLoader, chunk_blocks, classify_page, clean_text, garbled_ratio,
                            rows_from_words, score_ocr)

BODY = ("Remove the four bolts securing the relay bracket to the firewall. Disconnect the wiring harness "
        "connector and inspect the pins for corrosion. Torque the replacement bolts to 25 lb-ft and "
        "reconnect the harness. Verify the relay clicks when the ignition is switched on. ") * 3


def _png(w, h, draw_text=None) -> bytes:
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    if draw_text:
        for i in range(30):
            d.text((20, 20 + i * 26), draw_text, fill="black")
    else:
        d.rectangle((10, 10, w - 10, h - 10), outline="black", width=4)
        d.line((10, 10, w - 10, h - 10), fill="black", width=3)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(settings):
    path = settings.data_dir / "raw" / "manual.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    # page 1: native text + a ruled table + a captioned figure
    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 40), "TEST MANUAL TM 1-2345-678", fontsize=9)
    p.insert_textbox(pymupdf.Rect(72, 70, 540, 230), BODY, fontsize=10)
    x = [72, 140, 260, 470]
    ys = [250, 268, 286, 304, 322]
    for y in ys:
        p.draw_line((x[0], y), (x[-1], y))
    for xx in x:
        p.draw_line((xx, ys[0]), (xx, ys[-1]))
    rows = [["ITEM", "PART NUMBER", "DESCRIPTION"], ["1", "MS35338--44", "WASHER, LOCK . . . . . . ."],
            ["2", "AN960C416L", "WASHER, FLAT"], ["3", "6898739", "BOLT, MACHINE"]]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            p.insert_text((x[c] + 3, ys[r] + 13), cell, fontsize=9)
    p.insert_image(pymupdf.Rect(150, 360, 450, 600), stream=_png(600, 480))
    p.insert_text((200, 620), "Figure 7. Relay Control Wiring", fontsize=10)
    p.insert_image(pymupdf.Rect(72, 650, 92, 670), stream=_png(40, 40))  # tiny icon: ignored
    p.insert_text((300, 770), "7", fontsize=9)
    # page 2: native text only
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((72, 40), "TEST MANUAL TM 1-2345-678", fontsize=9)
    p2.insert_textbox(pymupdf.Rect(72, 70, 540, 400), BODY, fontsize=10)
    p2.insert_text((300, 770), "8", fontsize=9)
    # page 3: image-only (scanned)
    p3 = doc.new_page(width=612, height=792)
    p3.insert_image(p3.rect, stream=_png(1224, 1584, draw_text="SCANNED SERVICE BULLETIN TEXT LINE"))
    # page 4: blank
    doc.new_page(width=612, height=792)
    doc.save(path)
    return path


GOOD_OCR = [(w, 92.0) for w in "Inspect the fuel control unit linkage and replace worn bushings before reassembly".split()] * 4
BAD_OCR = [(w, 41.0) for w in "~~ |' ;; ,. =- ~ ._ Il| ^^ ;: ` ''".split()] * 5


def _loader(settings, path, words, pages=None):
    calls = []

    def fake_ocr(img):
        calls.append(img.size)
        return words

    return PdfLoader(settings, path, pages=pages, ocr_fn=fake_ocr), calls


# ---------------------------------------------------------------- routing

def test_page_router_classifies_synthetic_pdf(settings, tmp_path):
    pdf = make_pdf(settings)
    loader, calls = _loader(settings, pdf, GOOD_OCR)
    res = loader.load()
    assert res.pages_by_class == {"native": 2, "scanned": 1, "blank": 1}
    assert len(calls) == 1  # only the scanned page is OCR'd
    log = json.loads((settings.data_dir / "routing" / "manual_pages.json").read_text())
    assert [p["class"] for p in log] == ["native", "native", "scanned", "blank"]


@pytest.mark.parametrize("sig,expected", [
    (PageSignals(1, 0, 0, 0, 0, 0, 0, False), "blank"),
    (PageSignals(1, 10, 1, 0.95, 0.95, 0, 0, False), "scanned"),
    (PageSignals(1, 45, 1, 1.0, 1.0, 0, 0.1, True), "mixed"),      # captioned page-filling diagram: not a scan
    (PageSignals(1, 400, 1, 0.9, 0.9, 0, 0.7, False), "scanned"),  # garbled invisible text layer over a scan
    (PageSignals(1, 900, 1, 0.1, 0.1, 0, 0.05, False), "native"),
    (PageSignals(1, 120, 0, 0, 0, 0, 0.05, False), "mixed"),
])
def test_classify_page_rules(sig, expected):
    assert classify_page(sig) == expected


# ---------------------------------------------------------------- OCR gate

def test_ocr_gate_scores():
    assert score_ocr(GOOD_OCR, 60, 0.35).passed
    bad = score_ocr(BAD_OCR, 60, 0.35)
    assert not bad.passed and bad.mean_conf == 41.0 and bad.garbled_ratio > 0.35
    assert not score_ocr([], 60, 0.35).passed


def test_garbled_ratio_does_not_flag_short_english_words():
    assert garbled_ratio("NO. 2 OF THE ARMY TO BE IN A".split()) == 0.0
    assert garbled_ratio("|| ~~ ;; ok".split()) == 0.75


def test_ocr_gate_flags_garbled_page(settings, tmp_path):
    pdf = make_pdf(settings)
    res = _loader(settings, pdf, BAD_OCR)[0].load()
    assert res.ocr == {"pages_ocrd": 1, "pages_failed": 1}
    assert not any(u.provenance.page == 3 for u in res.units)  # never indexed
    assert len(res.rejected) == 1 and "OCR gate failed" in res.rejected[0].reason
    item = json.loads((settings.data_dir / "review_queue" / "manual_p0003.json").read_text())
    assert item["page"] == 3 and item["mean_conf"] == 41.0
    assert (settings.data_dir / "review_queue" / "manual_p0003.png").exists()


def test_ocr_text_from_passed_scan_becomes_text_unit(settings, tmp_path):
    pdf = make_pdf(settings)
    res = _loader(settings, pdf, GOOD_OCR)[0].load()
    scanned = [u for u in res.units if u.provenance.page == 3]
    assert scanned and all(u.type == "text" and u.meta["ocr"] and u.meta["ocr_conf"] == 92.0 for u in scanned)


# ---------------------------------------------------------------- regions

def test_regions_have_pages_ids_and_artefacts(settings, tmp_path):
    pdf = make_pdf(settings)
    res = _loader(settings, pdf, GOOD_OCR)[0].load()
    by_type = {t: [u for u in res.units if u.type == t] for t in ("figure", "table", "text")}

    [fig] = by_type["figure"]  # the tiny icon is ignored
    assert fig.provenance.unit_id == "manual:p0001:figure:001" and fig.provenance.bbox is not None
    assert fig.meta["manual_title"] == "Figure 7. Relay Control Wiring" and fig.meta["figure_number"] == "7"
    assert (settings.data_dir / fig.artefact_path).exists()
    assert res.stats["images_ignored_small"] >= 1

    [tab] = by_type["table"]
    assert tab.provenance.unit_id == "manual:p0001:table:001"
    assert tab.table.columns == ["ITEM", "PART NUMBER", "DESCRIPTION"]
    assert tab.table.rows[0] == ["1", "MS35338-44", "WASHER, LOCK"]  # doubled hyphen and dot leaders cleaned
    assert len(tab.table.rows) == 3

    texts = by_type["text"]
    assert {u.provenance.page for u in texts} == {1, 2, 3}
    assert all("TEST MANUAL" not in u.text for u in texts)  # repeated header removed
    assert all("WASHER, FLAT" not in u.text for u in texts if u.provenance.page == 1)  # table text not duplicated
    assert all(u.provenance.source_path.endswith("manual.pdf") for u in res.units)


def test_page_range_limits_routing(settings, tmp_path):
    pdf = make_pdf(settings)
    res = _loader(settings, pdf, GOOD_OCR, pages=range(2, 3))[0].load()
    assert res.pages_by_class == {"native": 1} and {u.provenance.page for u in res.units} == {2}
    assert parse_page_range("28-60") == range(28, 61) and parse_page_range("5") == range(5, 6)
    assert parse_page_range(None) is None


# ---------------------------------------------------------------- helpers

def test_rows_from_words_handles_missing_cells_and_wrapped_lines():
    cols = [(60, 90), (95, 130), (135, 200), (205, 400)]  # item, part no, NSN, description
    W = lambda x, y, t: (x, y, x + 20, y + 8, t)  # noqa: E731
    words = [W(65, 100, "2"), W(100, 100, "MS21043-5"), W(140, 100, "5310-00-881-0944"), W(210, 100, "NUT,"),
             W(240, 100, "SELF-LOCKING"),
             W(65, 112, "4"), W(100, 112, "6898739"), W(210, 112, "TURBINE"), W(250, 112, "ASSY"),
             W(210, 124, "SEE"), W(240, 124, "FIGURE"), W(280, 124, "8"), W(300, 124, "...........")]
    rows = rows_from_words(words, cols, anchor_col=0)
    assert rows == [["2", "MS21043-5", "5310-00-881-0944", "NUT, SELF-LOCKING"],
                    ["4", "6898739", "", "TURBINE ASSY SEE FIGURE 8"]]


def test_chunking_respects_limits():
    blocks = [" ".join(f"w{i}" for i in range(300)), " ".join(f"x{i}" for i in range(300)), "tiny"]
    chunks = chunk_blocks(blocks)
    assert len(chunks) == 2 and all(len(c.split()) <= 450 for c in chunks)
    assert chunk_blocks(["too short"]) == []


def test_clean_text():
    assert clean_text("TM 55--2840--241--23P  NUT . . . . . . end") == "TM 55-2840-241-23P NUT end"
