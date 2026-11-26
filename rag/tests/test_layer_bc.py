"""Layer B (answers, judge, citations) and Layer C (ops) metrics, the budget guard and the report. No network."""

import json

import pytest
from fastapi.testclient import TestClient

import eval.run_eval as run_eval
from app.ingest import EnginuityTask2Loader
from app.openrouter import OpenRouterClient, RateLimiter
from app.pipeline import build_index
from app.retrieve import Retriever
from app.server import create_app
from app.store import MemoryStore, index_meta_from_settings
from eval.judge import Judgment, LlmJudge, RubricJudge, key_facts, parse_judgment
from eval.metrics import compute_layer_b, compute_layer_c
from tests.conftest import chat_response, status_error
from tests.fixtures_t2 import LONG_CAPTION, make_t2_corpus

G = {"id": "q1", "question": "What is the part number of the plate?", "answer": "The part number is 5102841.",
     "context": "PLATE, CYLINDER BLK 5102841"}


def _client(settings, fake_sdk):
    return OpenRouterClient(settings, sdk_client=fake_sdk, limiter=RateLimiter(60000, sleep=lambda s: None),
                            sleep=lambda s: None)


# ---------------------------------------------------------------- judge

@pytest.mark.parametrize("raw,expected", [
    ('{"correct": true, "reason": "same part number"}', True),
    ('Sure. {"correct": false, "reason": "wrong number"} done', False),
    ("true - it matches", True),
    ("I think maybe", None),
    ('{"correct": "yes"}', None),
])
def test_parse_judgment(raw, expected):
    assert parse_judgment(raw)[0] is expected


def test_llm_judge_uses_judge_model_and_caches(settings, fake_sdk):
    s = settings.model_copy(update={"judge_model": "vendor/judge:free"})
    fake_sdk.queues["chat"].append(chat_response('{"correct": true, "reason": "matches"}'))
    judge = LlmJudge(s, _client(s, fake_sdk))
    j = judge.judge(G, "It is 5102841 [data-2:p0033:table:001].")
    assert j.correct is True and j.model == "vendor/judge:free" and not j.cached
    kind, kw = fake_sdk.calls[-1]
    assert kw["model"] == "vendor/judge:free" and kw["temperature"] == 0.0 and "5102841" in kw["messages"][0]["content"]
    n = len(fake_sdk.calls)
    again = judge.judge(G, "It is 5102841 [data-2:p0033:table:001].")
    assert again.cached and again.correct is True and len(fake_sdk.calls) == n
    assert judge.is_cached(G, "It is 5102841 [data-2:p0033:table:001].")


def test_llm_judge_defaults_to_text_model_and_survives_failure(settings, fake_sdk):
    fake_sdk.queues["chat"] += [status_error(503)] * 5
    j = LlmJudge(settings, _client(settings, fake_sdk)).judge(G, "answer")
    assert j.correct is None and "judge call failed" in j.reason and j.model == settings.text_model


def test_unparseable_judgment_is_not_cached(settings, fake_sdk):
    fake_sdk.queues["chat"].append(chat_response("hmm"))
    judge = LlmJudge(settings, _client(settings, fake_sdk))
    assert judge.judge(G, "x").correct is None and not judge.is_cached(G, "x")


def test_rubric_key_facts():
    assert key_facts("Use 2815-01-205-8758, qty 2. The 5/8-11 x 1 screw.") == ["2815-01-205-8758", "2", "5/8-11", "1"]
    r = RubricJudge()
    assert r.judge(G, "Order 5102841 [data-2:p0033:table:001]").correct is True
    assert r.judge(G, "Order 5102842").correct is False
    assert r.judge({"answer": "They are usually separate."}, "x").correct is None
    q = {"answer": "Yes — replace both seals."}
    assert r.judge(q, "Yes, replace them.").correct is True and r.judge(q, "No.").correct is False
    two = {"answer": "A total of 2 are required."}
    assert r.judge(two, "Order 2815 of them").correct is False  # short facts need a whole-token match


# ---------------------------------------------------------------- Layer B metrics

def _res(qid, status="answered", cite="f1", art=("f1", "figure"), correct=True, cited=None):
    return {"id": qid, "status": status, "targets": [{"type": "figure", "unit_id": "f1"},
                                                     {"type": "table", "unit_id": "t1"}],
            "citation_unit_id": cite if status == "answered" else None,
            "artefact": {"unit_id": art[0], "type": art[1]} if art else None,
            "model_cited": cited or ([cite] if cite else []),
            "judgment": {"correct": correct} if status == "answered" else None}


def test_compute_layer_b():
    results = [_res("a"),
               _res("b", cite="t1", art=("t1", "table")),
               _res("c", cite="f9", art=("f9", "figure"), correct=True),  # right answer, wrong source
               _res("d", cite="f9", art=("f9", "figure"), correct=False),
               _res("e", status="abstained", art=None),
               {"id": "f", "error": "upstream", "targets": []}]
    b = compute_layer_b(results)
    assert (b["n"], b["errors"], b["answered"], b["abstained"]) == (6, 1, 4, 1)
    assert b["citation_accuracy"] == 0.5 and b["wrong_source_rate"] == 0.5 and b["artefact_correctness"] == 0.5
    assert b["answer_correct_of_judged"] == 0.75 and b["answer_correct_of_all"] == 3 / 5
    assert b["correct_but_wrong_source"] == 1 and b["abstain_rate"] == 0.2
    assert b["by_artefact_type"]["table"] == {"answered": 1, "artefact_correct": 1.0, "citation_accuracy": 1.0}


def test_artefact_must_match_target_type():
    r = _res("a", cite="f1", art=("f1", "table"))  # right id, wrong type
    assert compute_layer_b([r])["artefact_correctness"] == 0.0


def test_compute_layer_c():
    q = [{"timings_ms": {"embed": 100, "search": 5, "generate": 900, "total": 1010}, "model_calls": 2, "retries": 1},
         {"timings_ms": {"embed": 0, "search": 4, "generate": 0, "total": 6}, "model_calls": 0, "retries": 0}]
    c = compute_layer_c(q, {"timings_s": {"total": 12.5}, "index_size_bytes": 2048, "units_by_type": {"figure": 1}},
                        requests_per_minute=18, judge_calls=3, live_embed_ms=[300.0, 500.0])
    assert c["calls_per_query_measured"] == 1.0 and c["calls_per_query"] == 2.0
    assert c["queries_per_minute_under_cap"] == 9.0 and c["retries"] == 1
    assert c["latency_ms"]["generation_p50"] == 900 and c["ingestion_s"] == 12.5 and c["judge_calls"] == 3
    lat = c["latency_ms"]
    assert lat["embed_live_p50"] == 400.0 and lat["retrieval_p50"] == 404.5 and lat["retrieval_cached_p50"] == 54.5
    assert compute_layer_c(q, {}, 18)["latency_ms"]["retrieval_p50"] is None  # not measured without live calls


def test_live_embed_bypasses_cache(settings, client, fake_sdk):
    client.embed_texts(["q"], kind="query")
    n = fake_sdk.count("embed")
    assert len(run_eval.measure_live_embed_ms(client, ["q", "r"], 2)) == 2 and fake_sdk.count("embed") == n + 2


# ---------------------------------------------------------------- run_layer_b through the API

@pytest.fixture
def api(settings, fake_sdk):
    fake_sdk.chat_reply = LONG_CAPTION
    map_path = make_t2_corpus(settings.data_dir)
    client = _client(settings, fake_sdk)
    store = MemoryStore(settings.data_dir / "index", index_meta=index_meta_from_settings(settings))
    build_index(settings, ["enginuity-t2"], reset=True, client=client, store=store,
                ingested=[EnginuityTask2Loader(settings, mapping_path=map_path).load()])
    retriever = Retriever(settings, client=client, store=store)
    app = TestClient(create_app(settings, retriever_factory=lambda s: retriever))

    def query(body):
        r = app.post("/query", json=body)
        return r.status_code, r.json()

    return query, retriever


class StubJudge:
    def __init__(self):
        self.seen = []

    def judge(self, g, answer):
        self.seen.append(answer)
        return Judgment(True, "stub", "stub", "vendor/judge:free")


def test_run_layer_b_records_answers_citations_and_ops(api, fake_sdk):
    query, retriever = api
    top = retriever.retrieve("q", k=1).hits[0].unit.unit_id
    fake_sdk.chat_reply = f"The plate is 5102841 [{top}] [not:a:real:id]."
    gold = [{"id": "q1", "question": "q", "question_kind": "part_number", "split": "dev", "answer": "5102841",
             "targets": [{"type": "figure", "unit_id": top, "document_id": "data-2", "page": 1}]}]
    stub = StubJudge()
    results, ops = run_eval.run_layer_b(gold, query, stub)
    [r] = results
    assert r["status"] == "answered" and r["citation_unit_id"] == top and r["model_cited"] == [top]
    assert r["invalid_citations"] == ["not:a:real:id"] and r["judgment"]["correct"] is True
    assert r["timings_ms"]["generate"] >= 0 and r["model_calls"] >= 1 and "retries" in r
    assert stub.seen == [r["answer_text"]] and ops["judge_calls"] == 1
    assert compute_layer_b(results)["citation_accuracy"] == 1.0


def test_run_layer_b_continues_past_upstream_errors_then_stops():
    calls = []

    def query(body):
        calls.append(body)
        return 502, {"error": {"code": "upstream_model_error", "message": "429 from upstream"}}

    gold = [{"id": f"q{i}", "question": "x", "question_kind": "other", "split": "dev", "answer": "a",
             "targets": []} for i in range(6)]
    results, ops = run_eval.run_layer_b(gold, query, StubJudge())
    assert len(calls) == 3 and all(r["error"] for r in results)
    assert "3 consecutive upstream errors" in ops["stopped_early"]


# ---------------------------------------------------------------- budget guard + report

def _gold(n):
    return [{"id": f"q{i}", "question": f"question {i}", "question_kind": "other", "split": "dev", "answer": "a",
             "context": "", "targets": [{"type": "figure", "unit_id": "f", "document_id": "d", "page": 1}]}
            for i in range(n)]


def test_estimate_layer_b_calls(settings, client):
    est = run_eval.estimate_layer_b_calls(_gold(20), client, settings, "llm")
    assert est == {"questions": 20, "embed": 2, "generate": 20, "judge": 20, "total": 42}
    assert run_eval.estimate_layer_b_calls(_gold(20), client, settings, "rubric")["judge"] == 0


def test_layer_b_over_20_questions_needs_yes(settings, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "get_settings", lambda: settings)
    monkeypatch.setattr(run_eval, "load_gold", lambda: _gold(25))
    monkeypatch.setattr(run_eval, "read_report", lambda s: {"corpora": ["pdf:d"]})
    assert run_eval.main(["--layers", "B"]) == 3
    out = capsys.readouterr()
    assert "25 questions -> 25 generation + 25 judge" in out.out and "needs --yes" in out.err


def test_bad_layers_rejected():
    assert run_eval.main(["--layers", "A,Z"]) == 2


def test_report_has_t4_spot_check_and_layer_c(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "REPORTS", tmp_path)
    qb = [{**_res(f"q{i}"), "question": "Q?", "gold_answer": "G", "answer_text": "A | pipe",
           "judgment": {"correct": i % 2 == 0, "reason": "r"}} for i in range(12)]
    report = {"tag": "t", "created_at": "now", "layers": ["B", "C"], "split": "all", "sample": 12, "seed": 7,
              "n_questions": 12, "k": 10, "config": {"text_model": "vendor/text:free"}, "index": {},
              "variant": {"index": {"figure_index_mode": "caption"}, "retrieval": {"hybrid_bm25": False}},
              "model_calls": {}, "ops": {}, "metrics_b": compute_layer_b(qb), "questions_b": qb, "ops_b": {},
              "judge": {"kind": "llm", "model": "vendor/text:free", "prompt_version": "v1"},
              "metrics_c": compute_layer_c([], {}, 18)}
    _, md = run_eval.write_report(report, "t")
    text = md.read_text(encoding="utf-8")
    assert "## T4: answer quality (Layer B)" in text and "Wrong-source rate" in text
    assert "Judge spot-check (10 judgments" in text and text.count("|  |") == 10
    assert "A \\| pipe" in text  # table cells escaped
    assert "grades its own answers" in text and "## Layer C: operations" in text
    assert json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))["metrics_b"]["n"] == 12
