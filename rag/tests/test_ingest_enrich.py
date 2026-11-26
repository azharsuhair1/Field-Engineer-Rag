import json

import pytest

from app.enrich import caption_problem, enrich_units, linearise_table
from app.ingest import EnginuityTask2Loader, _split_row, parse_tsv
from app.schemas import Provenance, TableData, Unit
from tests.fixtures_t2 import LONG_CAPTION, make_t2_corpus
from tests.conftest import status_error

COLS = ["item_no", "part_no", "description", "uoc", "quantity"]


# ---------------------------------------------------------------- TSV repair (the 12 real malformed rows)

@pytest.mark.parametrize("line,expected", [
    ("19  5104089 BOLT,SELF-LOCKING 1/4-20 X 1/2      8", ["19", "5104089", "BOLT,SELF-LOCKING 1/4-20 X 1/2", "", "8"]),
    ("15  23503754    SCREW       3", ["15", "23503754", "SCREW", "", "3"]),
    ("18  5198988\tWASHER.FLAT\t\t2", ["18", "5198988", "WASHER.FLAT", "", "2"]),
    ("22  5149154\tRING,RETAINING\t\t1", ["22", "5149154", "RING,RETAINING", "", "1"]),
    ("11\t59982S  NUT,HEX\t\t3", ["11", "59982S", "NUT,HEX", "", "3"]),
    ("16  79031   GASKET  1", ["16", "79031", "GASKET", "", "1"]),
    ("21\t2434    LOCKWASHER NO. 10\t\t3", ["21", "2434", "LOCKWASHER NO. 10", "", "3"]),
    ("22  35510\tSCREW\t\t1", ["22", "35510", "SCREW", "", "1"]),
    ("24\tB1821BH031C075N SCREW,CAP,HEX 5/16-18 X 3/4\t\t2",
     ["24", "B1821BH031C075N", "SCREW,CAP,HEX 5/16-18 X 3/4", "", "2"]),
    ("25  MS90725-14\tSCREW,CAP,HEX 1/4-20 X 2\t\t2", ["25", "MS90725-14", "SCREW,CAP,HEX 1/4-20 X 2", "", "2"]),
    ("26\tMS35338-44  WASHER,LOCK, 1/4\t\t2", ["26", "MS35338-44", "WASHER,LOCK, 1/4", "", "2"]),
    ("31\t77916\tBUSHING,SLEEVE      1", ["31", "77916", "BUSHING,SLEEVE", "", "1"]),
])
def test_malformed_tsv_rows_are_repaired(line, expected):
    cells, repaired, malformed = _split_row(line, 5, COLS)
    assert cells == expected and repaired and not malformed


def test_well_formed_row_untouched():
    cells, repaired, _ = _split_row("1\t8923317\tENGINE  BLOCK,DIESEL\t\t1", 5, COLS)
    assert cells == ["1", "8923317", "ENGINE  BLOCK,DIESEL", "", "1"] and not repaired


def test_parse_tsv_counts_repairs(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("item_no\tpart_no\tdescription\tuoc\tquantity\n1\tA1\tX\t\t1\n16  79031   GASKET  1\n", encoding="utf-8")
    table, repaired, warnings = parse_tsv(p)
    assert table.columns == COLS and len(table.rows) == 2 and repaired == 1 and warnings == []


# ---------------------------------------------------------------- Tier A loader

def test_loader_builds_units_with_real_pages(settings):
    map_path = make_t2_corpus(settings.data_dir)
    res = EnginuityTask2Loader(settings, mapping_path=map_path).load()
    ids = {u.meta["source_item"]: u for u in res.units}

    fig = ids["enginuity-t2/figure_01"]
    assert fig.provenance.unit_id == "data-2:p0028:figure:001"
    assert (fig.provenance.document_id, fig.provenance.page) == ("data-2", 28)
    assert fig.meta["manual_title"] == "Figure 3. Cylinder Block"
    assert fig.search_text == ""  # filled by enrich; manual title is NOT in the baseline search text
    assert fig.meta["linked_unit_ids"] == ["data-2:p0029:table:001", "data-2:p0030:table:001"]
    assert (settings.data_dir / fig.artefact_path).exists()
    assert fig.provenance.source_path == "raw/enginuity/task-2-question-answering/figures/figure_01.png"

    tab = ids["enginuity-t2/table_01_1"]
    assert tab.provenance.unit_id == "data-2:p0029:table:001"
    assert tab.table.caption == "Repair parts list, Figure 3"
    assert tab.table.rows[2] == ["19", "5104089", "BOLT,SELF-LOCKING 1/4-20 X 1/2", "", "8"]
    assert tab.meta["rows_repaired"] == 1
    assert tab.meta["table_image"].endswith("tables/table_01_1.png")
    assert tab.meta["linked_unit_ids"] == ["data-2:p0028:figure:001"]
    saved = json.loads((settings.data_dir / tab.artefact_path).read_text(encoding="utf-8"))
    assert saved == tab.table.model_dump()

    assert ids["enginuity-t2/table_01_2"].meta["table_image"] is None
    assert [r.reason for r in res.rejected] == ["no page mapping for figure"]
    assert "figure_03" in res.rejected[0].source
    assert sum(u.type == "figure" for u in res.units) == 2 and sum(u.type == "table" for u in res.units) == 3


def test_loader_is_deterministic(settings):
    map_path = make_t2_corpus(settings.data_dir)
    a = EnginuityTask2Loader(settings, mapping_path=map_path).load()
    b = EnginuityTask2Loader(settings, mapping_path=map_path).load()
    assert [u.provenance.unit_id for u in a.units] == [u.provenance.unit_id for u in b.units]


# ---------------------------------------------------------------- enrichment

def test_table_linearisation_keeps_structured_rows_unchanged():
    table = TableData(columns=["item_no", "part_no", "description", "uoc", "quantity"],
                      rows=[["1", "MS35338-44", "WASHER,  LOCK", "", "4"]], caption="Repair parts list, Figure 3")
    before = table.model_copy(deep=True)
    text = linearise_table(table, "data-2", 29, "Section II. Repair Parts List")
    assert table == before
    assert text.splitlines() == [
        "Table: Repair parts list, Figure 3 | Section: Section II. Repair Parts List | Source: data-2 p.29",
        "Columns: ITEM NO | PART NO | DESCRIPTION | UOC | QUANTITY",
        "Row 1: ITEM NO=1; PART NO=MS35338-44; DESCRIPTION=WASHER, LOCK; QUANTITY=4",
    ]


@pytest.mark.parametrize("caption,reason", [
    ("", "empty"),
    ("A gear.", "too short"),
    ("This diagram shows a mechanical assembly with several parts arranged around a central housing and "
     "some fasteners holding everything together in place", "generic"),
])
def test_bad_captions_are_flagged(caption, reason):
    assert reason in caption_problem(caption)


def test_specific_caption_passes():
    assert caption_problem(LONG_CAPTION) is None


def _figure_unit(settings, tmp_path) -> Unit:
    from PIL import Image
    img = settings.data_dir / "artefacts" / "figures" / "f.png"
    img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 40), "white").save(img)
    return Unit(type="figure", search_text="", artefact_path="artefacts/figures/f.png",
                provenance=Provenance(document_id="data-2", page=28, unit_id="data-2:p0028:figure:001"))


def test_empty_caption_is_rejected(settings, client, fake_sdk, tmp_path):
    from tests.conftest import chat_response
    fake_sdk.queues["chat"] += [chat_response(""), chat_response("")]  # primary and fallback both empty
    res = enrich_units([_figure_unit(settings, tmp_path)], client, settings.data_dir)
    assert res.units == []
    assert "empty response" in res.rejected[0].reason and res.rejected[0].unit_id == "data-2:p0028:figure:001"


def test_caption_failure_rejects_unit_but_continues(settings, client, fake_sdk, tmp_path):
    fake_sdk.queues["chat"] += [status_error(404, "No endpoints found")] * 2
    table = Unit(type="table", search_text="", table=TableData(columns=["a"], rows=[["1"]]),
                 provenance=Provenance(document_id="data-2", page=29, unit_id="data-2:p0029:table:001"))
    res = enrich_units([_figure_unit(settings, tmp_path), table], client, settings.data_dir)
    assert [u.type for u in res.units] == ["table"]
    assert "captioning failed" in res.rejected[0].reason


def test_figure_search_text_is_caption_only(settings, client, fake_sdk, tmp_path):
    fake_sdk.chat_reply = LONG_CAPTION
    u = _figure_unit(settings, tmp_path)
    u.meta["manual_title"] = "Figure 3. Cylinder Block"
    res = enrich_units([u], client, settings.data_dir)
    out = res.units[0]
    assert out.search_text == LONG_CAPTION
    assert out.meta["caption_model"] == "vendor/vision-a:free" and out.meta["caption_prompt_version"] == "v1"
    assert out.artefact_path == u.artefact_path  # artefact untouched
