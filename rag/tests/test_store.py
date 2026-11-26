"""Store tests run against both backends. Qdrant uses its local in-process mode, so no network is touched."""

import logging

import numpy as np
import pytest
from qdrant_client import QdrantClient

from app.schemas import Hit, Provenance, TableData, Unit, citation_label, make_unit_id
from app.store import MemoryStore, QdrantStore, point_id, provenance_problem

DIMS = 8
META = {"embed_model": "vendor/embed:free", "embed_dims": DIMS, "figure_index_mode": "caption"}


def unit(utype="figure", page=28, idx=1, doc="data-2", unit_id="auto", **kw) -> Unit:
    uid = make_unit_id(doc, page, utype, idx) if unit_id == "auto" else unit_id
    return Unit(type=utype, search_text=f"{utype} {idx} on page {page}",
                provenance=Provenance(document_id=doc, page=page, unit_id=uid,
                                      source_path=f"raw/{utype}_{idx}.png"), **kw)


def vec(seed: int) -> list[float]:
    return np.random.default_rng(seed).normal(size=DIMS).tolist()


@pytest.fixture(params=["memory", "qdrant"])
def store(request, tmp_path):
    if request.param == "memory":
        s = MemoryStore(tmp_path / "index", index_meta=META)
    else:
        s = QdrantStore("test_units", client=QdrantClient(":memory:"), index_meta=META)
    s.reset(DIMS)
    return s


# ---------------------------------------------------------------- schema helpers

def test_unit_id_format():
    assert make_unit_id("data-2", 28, "figure", 1) == "data-2:p0028:figure:001"


def test_citation_label():
    p = Provenance(document_id="data-2", page=28, unit_id="data-2:p0028:figure:001")
    assert citation_label(p) == "data-2 › p.28 › data-2:p0028:figure:001"
    assert "no page" in citation_label(Provenance(document_id="d", page=None, unit_id="x"))


def test_point_id_is_stable_uuid():
    assert point_id("data-2:p0028:figure:001") == point_id("data-2:p0028:figure:001")
    assert point_id("a") != point_id("b")


# ---------------------------------------------------------------- provenance fence (G3)

@pytest.mark.parametrize("field,value", [("page", None), ("page", 0), ("document_id", None), ("document_id", "  "),
                                         ("unit_id", None), ("unit_id", "")])
def test_provenance_problem_names_the_field(field, value):
    u = unit()
    setattr(u.provenance, field, value)
    assert field in provenance_problem(u)


def test_store_rejects_unit_without_page(store, caplog):
    bad = unit(idx=2)
    bad.provenance.page = None
    with caplog.at_level(logging.WARNING, logger="app.store"):
        res = store.upsert([unit(), bad], [vec(1), vec(2)])
    assert res.accepted == ["data-2:p0028:figure:001"]
    assert len(res.rejected) == 1 and "page" in res.rejected[0].reason
    assert res.rejected[0].source == "raw/figure_2.png"
    assert "rejected" in caplog.text and "page" in caplog.text
    assert store.get(bad.provenance.unit_id) is None
    assert sum(store.count_by_type().values()) == 1


def test_store_rejects_unit_without_document(store):
    bad = unit()
    bad.provenance.document_id = None
    res = store.upsert([bad], [vec(1)])
    assert res.accepted == [] and "document_id" in res.rejected[0].reason
    assert sum(store.count_by_type().values()) == 0


def test_store_rejects_unit_without_unit_id(store):
    bad = unit(unit_id=None)
    res = store.upsert([bad], [vec(1)])
    assert res.accepted == [] and "unit_id" in res.rejected[0].reason
    assert sum(store.count_by_type().values()) == 0


def test_store_rejects_wrong_dimension_and_nan(store):
    res = store.upsert([unit(idx=1), unit(idx=2)], [[0.1] * (DIMS + 1), [float("nan")] * DIMS])
    assert res.accepted == []
    assert "dims" in res.rejected[0].reason and "NaN" in res.rejected[1].reason


def test_upsert_without_reset_fails_closed(tmp_path):
    from app.errors import ConfigError
    s = MemoryStore(tmp_path / "fresh")
    with pytest.raises(ConfigError):
        s.upsert([unit()], [vec(1)])


# ---------------------------------------------------------------- search, get, counts

def test_type_filter_applied_in_search(store):
    units = [unit("figure", 28, 1), unit("table", 29, 1), unit("table", 30, 1), unit("text", 31, 1)]
    query = vec(99)
    vectors = [vec(1), vec(2), vec(3), query]  # the text unit is the closest match overall
    store.upsert(units, vectors)

    unfiltered = store.search(query, k=4)
    assert unfiltered[0].unit.type == "text" and unfiltered[0].rank == 1

    tables = store.search(query, k=4, type_filter="table")
    assert [h.unit.type for h in tables] == ["table", "table"]
    assert [h.rank for h in tables] == [1, 2]
    assert store.search(query, k=4, type_filter="figure")[0].unit.unit_id == "data-2:p0028:figure:001"


def test_search_scores_are_cosine_and_ranked(store):
    store.upsert([unit(idx=1), unit(idx=2)], [vec(1), vec(2)])
    hits = store.search(vec(1), k=2)
    assert isinstance(hits[0], Hit)
    assert hits[0].unit.unit_id == "data-2:p0028:figure:001"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].score >= hits[1].score
    assert hits[0].citation == "data-2 › p.28 › data-2:p0028:figure:001"


def test_get_round_trips_full_unit(store):
    t = unit("table", 29, 1, table=TableData(columns=["item_no", "part_no"], rows=[["1", "8923317"]], caption="Fig 3"),
             artefact_path="artefacts/tables/data-2_p0029_table_001.json",
             meta={"source_item": "enginuity-t2/table_01_1", "linked_unit_ids": ["data-2:p0028:figure:001"]})
    t.provenance.bbox = (1.0, 2.0, 3.0, 4.0)
    store.upsert([t], [vec(1)])
    got = store.get("data-2:p0029:table:001")
    assert got == t


def test_upsert_is_idempotent_by_unit_id(store):
    store.upsert([unit()], [vec(1)])
    store.upsert([unit()], [vec(2)])
    assert store.count_by_type() == {"text": 0, "figure": 1, "table": 0}


def test_payload_records_index_meta(store):
    store.upsert([unit()], [vec(1)])
    if isinstance(store, MemoryStore):
        payload = store._payloads[0]
    else:
        payload = store.client.retrieve(store.collection, ids=[point_id("data-2:p0028:figure:001")])[0].payload
    for key in ("document_id", "page", "unit_id", "type", "search_text", "embed_model", "embed_dims",
                "figure_index_mode"):
        assert key in payload
    assert payload["embed_model"] == "vendor/embed:free"


def test_reset_clears(store):
    store.upsert([unit()], [vec(1)])
    store.reset(DIMS)
    assert sum(store.count_by_type().values()) == 0 and store.search(vec(1), k=3) == []


# ---------------------------------------------------------------- memory persistence + rebuilds

def test_memory_store_persists_across_instances(tmp_path):
    a = MemoryStore(tmp_path / "idx", index_meta=META)
    a.reset(DIMS)
    a.upsert([unit("figure", 28, 1), unit("table", 29, 1)], [vec(1), vec(2)])
    b = MemoryStore(tmp_path / "idx", index_meta=META)
    assert b.count_by_type() == {"text": 0, "figure": 1, "table": 1}
    assert b.search(vec(2), k=1)[0].unit.unit_id == "data-2:p0029:table:001"


def test_rebuild_twice_same_counts(tmp_path):
    units = [unit("figure", 28, 1), unit("table", 29, 1), unit("table", 30, 1)]
    counts = []
    for _ in range(2):
        s = MemoryStore(tmp_path / "idx", index_meta=META)
        s.reset(DIMS)
        s.upsert(units, [vec(i) for i in range(len(units))])
        counts.append(s.count_by_type())
    assert counts[0] == counts[1] == {"text": 0, "figure": 1, "table": 2}
