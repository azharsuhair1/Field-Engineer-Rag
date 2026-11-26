"""ViDoRe gold: corpus_id -> page mapping, English-only, all-pages-local filter, page-level scoring."""

import eval.run_eval as run_eval
from eval.metrics import compute_layer_a, compute_layer_b, ref_matches
from eval.vidore import build_vidore_gold, page_targets

CORPUS = {"10": {"doc_id": "TO_A", "page": 5}, "11": {"doc_id": "TO_A", "page": 6},
          "12": {"doc_id": "TO_B", "page": 1}, "13": {"doc_id": "TO_C", "page": 9}}
QUERIES = [
    {"query_id": 1, "query": " How do I bond the hose? ", "language": "english", "query_types": ["extractive"],
     "answer": "Clip the cable.", "raw_answers": ["Clip it", "Use the clip"]},
    {"query_id": 2, "query": "Spans two docs", "language": "english", "query_types": ["multi-hop"], "answer": "x",
     "raw_answers": []},
    {"query_id": 3, "query": "Wie?", "language": "german", "query_types": ["open-ended"], "answer": "y",
     "raw_answers": []},
    {"query_id": 4, "query": "Only on a missing doc", "language": "english", "query_types": ["boolean"],
     "answer": "z", "raw_answers": []},
]
QRELS = [
    {"query_id": 1, "corpus_id": 10, "score": 2, "content_type": ["Text", "Table"]},
    {"query_id": 1, "corpus_id": 11, "score": 1, "content_type": ["Infographic"]},
    {"query_id": 2, "corpus_id": 10, "score": 1, "content_type": ["Text"]},
    {"query_id": 2, "corpus_id": 13, "score": 1, "content_type": ["Text"]},
    {"query_id": 3, "corpus_id": 12, "score": 1, "content_type": ["Text"]},
    {"query_id": 4, "corpus_id": 13, "score": 1, "content_type": ["Other"]},
]


def test_build_vidore_gold_keeps_english_questions_with_all_pages_local():
    gold, stats = build_vidore_gold(QUERIES, QRELS, CORPUS, available={"TO_A", "TO_B"})
    assert [g["id"] for g in gold] == ["vid-q0001"]
    assert stats["english_with_qrels"] == 3 and stats["skipped_not_local"] == 2
    [g] = gold
    assert g["question"] == "How do I bond the hose?" and g["source"] == "vidore"
    assert g["question_kind"] == "extractive" and g["context"] == "Clip it | Use the clip"
    assert [(t["document_id"], t["page"], t["type"]) for t in g["targets"]] == [
        ("TO_A", 5, "table"), ("TO_A", 5, "text"), ("TO_A", 6, "figure")]
    assert all(t["unit_id"] is None for t in g["targets"])


def test_untyped_qrel_becomes_page_only_target():
    [t] = page_targets({"corpus_id": 13, "score": 1, "content_type": ["Other"]}, CORPUS)
    assert t["type"] is None and t["page"] == 9


def _hit(uid, utype, doc, page):
    return {"unit_id": uid, "type": utype, "document_id": doc, "page": page}


def test_page_targets_never_count_as_unit_hits():
    targets = [{"type": "text", "unit_id": None, "document_id": "TO_A", "page": 5}]
    r = {"targets": targets, "ranked": [_hit("TO_A:p0005:figure:001", "figure", "TO_A", 5),
                                        _hit("TO_A:p0005:text:001", "text", "TO_A", 5)]}
    assert compute_layer_a([r], mode="unit")["by_type"]["text"]["recall@5"] == 0.0
    assert compute_layer_a([r], mode="page+type")["by_type"]["text"]["mrr@10"] == 0.5
    assert compute_layer_a([r], mode="page")["by_type"]["text"]["mrr@10"] == 1.0


def test_ref_matches_unit_and_page_targets():
    unit_t = {"type": "table", "unit_id": "u1", "document_id": "d", "page": 2}
    page_t = {"type": "text", "unit_id": None, "document_id": "d", "page": 2}
    untyped = {"type": None, "unit_id": None, "document_id": "d", "page": 2}
    assert ref_matches({"unit_id": "u1", "type": "table"}, unit_t, need_type=True)
    assert not ref_matches({"unit_id": "u1", "type": "figure"}, unit_t, need_type=True)
    assert ref_matches(_hit("x", "text", "d", 2), page_t) and not ref_matches(_hit("x", "figure", "d", 2), page_t)
    assert ref_matches(_hit("x", "figure", "d", 2), untyped) and not ref_matches(_hit("x", "figure", "d", 2),
                                                                                  untyped, need_type=True)
    assert not ref_matches(None, page_t)


def test_layer_b_citation_on_relevant_page():
    targets = [{"type": "text", "unit_id": None, "document_id": "TO_A", "page": 5}]
    good = {"status": "answered", "targets": targets, "citation": _hit("TO_A:p0005:text:002", "text", "TO_A", 5),
            "artefact": _hit("TO_A:p0005:text:002", "text", "TO_A", 5), "judgment": {"correct": True}}
    bad = {**good, "citation": _hit("TO_A:p0007:text:001", "text", "TO_A", 7),
           "artefact": _hit("TO_A:p0007:text:001", "text", "TO_A", 7)}
    b = compute_layer_b([good, bad])
    assert b["citation_accuracy"] == 0.5 and b["artefact_correctness"] == 0.5 and b["correct_but_wrong_source"] == 1


def test_filter_to_index():
    gold = [{"id": "e", "targets": [{"document_id": "data-2"}]},
            {"id": "v", "targets": [{"document_id": "TO_A"}, {"document_id": "TO_A"}]},
            {"id": "w", "targets": [{"document_id": "TO_B"}]}]
    kept, skipped = run_eval.filter_to_index(gold, {"corpora": ["enginuity-t2", "pdf:TO_A:1-40"]})
    assert [g["id"] for g in kept] == ["e", "v"] and skipped == 1
    assert run_eval.primary_mode({"source": "vidore"}) == "page+type" and run_eval.primary_mode({}) == "unit"
