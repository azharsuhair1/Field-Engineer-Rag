"""Answering: drop unsourced hits, let the top sourced hit choose the artefact, ground the answer, or abstain."""

from __future__ import annotations

import re
import time

from .config import Settings
from .retrieve import Retrieval, Retriever
from .schemas import Artefact, Citation, Hit, QueryResponse, UnitType, citation_label, source_item

ANSWER_PROMPT_VERSION = "v1"
ANSWER_SYSTEM_PROMPT = """Answer the engineer's question using ONLY the provided sources (figure image and/or units below).
Cite every claim with its unit id in square brackets, e.g. [data-7:p0012:figure:002].
If the sources do not contain the answer, reply exactly: INSUFFICIENT_SOURCES.
Be brief: at most 3 sentences."""
INSUFFICIENT = "INSUFFICIENT_SOURCES"
CONTEXT_UNITS = 3
MAX_UNIT_CHARS = 6000
_BRACKETS = re.compile(r"\[([^\[\]]+)\]")


def is_sourced(hit: Hit) -> bool:
    p = hit.unit.provenance
    return bool(p.document_id) and isinstance(p.page, int) and p.page >= 1 and bool(p.unit_id)


def unit_context(hit: Hit) -> str:
    u, p = hit.unit, hit.unit.provenance
    body = u.text if u.type == "text" and u.text else u.search_text
    if len(body) > MAX_UNIT_CHARS:
        body = body[:MAX_UNIT_CHARS] + " …[truncated]"
    return f"[{p.unit_id}] ({u.type}, {p.document_id} p.{p.page})\n{body}"


def clean_citations(answer: str, allowed: set[str]) -> tuple[str, list[str], list[str]]:
    """Keep only citations to provided unit ids. Returns (text, valid_cited, invalid_removed)."""
    valid: list[str] = []
    invalid: list[str] = []

    def repl(m: re.Match) -> str:
        parts = [x.strip() for x in re.split(r"[;,]", m.group(1)) if x.strip()]
        if not any(":" in x for x in parts):
            return m.group(0)  # not a citation, e.g. "[sic]" or "[1/2 in]"
        keep = []
        for x in parts:
            if x in allowed:
                keep.append(x)
                if x not in valid:
                    valid.append(x)
            else:
                invalid.append(x)
        return f"[{', '.join(keep)}]" if keep else ""

    text = _BRACKETS.sub(repl, answer)
    text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    return text, valid, invalid


class Answerer:
    def __init__(self, settings: Settings, retriever: Retriever) -> None:
        self.s = settings
        self.retriever = retriever
        self.client = retriever.client

    def _response(self, *, status: str, r: Retrieval, t0: float, gen_ms: int, calls_before: int, retries_before: int,
                  top: Hit | None = None, answer_text: str | None = None, cited: set[str] | None = None,
                  reason: str | None = None, models: dict | None = None, meta: dict | None = None) -> QueryResponse:
        cited = cited or set()
        artefact = citation = None
        if top is not None:
            u, p = top.unit, top.unit.provenance
            artefact = Artefact(unit_id=p.unit_id, type=u.type, url=f"/artefact/{p.unit_id}",
                                table=u.table if u.type == "table" else None,
                                text=u.text if u.type == "text" else None)
            if status == "answered":
                citation = Citation(document_id=p.document_id, page=p.page, unit_id=p.unit_id,
                                    label=citation_label(p))
                cited = cited | {p.unit_id}
        return QueryResponse(
            status=status,  # type: ignore[arg-type]
            answer_type=top.unit.type if top is not None else None,
            answer_text=answer_text,
            artefact=artefact,
            citation=citation,
            sources=[source_item(h, cited=h.unit.provenance.unit_id in cited) for h in r.hits],
            abstain_reason=reason,
            timings_ms={**r.timings_ms, "generate": gen_ms, "total": round((time.perf_counter() - t0) * 1000)},
            model_calls=self.client.stats()["total_calls"] - calls_before,
            models_used={"embed": self.s.embed_model, **(models or {})},
            meta={"retrieval_mode": r.mode, "retries": self.client.stats()["total_retries"] - retries_before,
                  **(meta or {})},
        )

    def answer(self, question: str, k: int | None = None, type_filter: UnitType | None = None) -> QueryResponse:
        t0 = time.perf_counter()
        stats = self.client.stats()
        calls_before, retries_before = stats["total_calls"], stats["total_retries"]
        r = self.retriever.retrieve(question, k, type_filter)
        common = dict(r=r, t0=t0, calls_before=calls_before, retries_before=retries_before)
        sourced = [h for h in r.hits if is_sourced(h)]
        if not r.hits:
            return self._response(status="abstained", gen_ms=0, reason="nothing relevant was retrieved", **common)
        if not sourced:
            return self._response(status="abstained", gen_ms=0,
                                  reason="no retrieved unit has a resolvable page", **common)
        top = sourced[0]
        if self.s.min_score is not None:
            # The floor is calibrated on cosine similarity; with hybrid fusion use the best dense score retrieved.
            sims = [h.similarity for h in sourced if h.similarity is not None]
            best = max(sims) if sims else None
            if best is None or best < self.s.min_score:
                shown = "no dense similarity" if best is None else f"best match scored {best:.2f}"
                return self._response(status="abstained", gen_ms=0,
                                      reason=f"{shown}, below the {self.s.min_score} floor", **common)

        context = sourced[:CONTEXT_UNITS]
        allowed = {h.unit.provenance.unit_id for h in context}
        context_text = "\n\n".join(unit_context(h) for h in context)
        g0 = time.perf_counter()
        if top.unit.type == "figure" and top.unit.artefact_path:
            model = self.s.figure_model
            raw = self.client.vision_chat(model, question, self.s.data_dir / top.unit.artefact_path,
                                          context_text, max_tokens=300, role="figure",
                                          system=ANSWER_SYSTEM_PROMPT)
        else:
            model = self.s.text_model
            raw = self.client.chat(model, [{"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                                           {"role": "user", "content": f"{question}\n\nSources:\n{context_text}"}],
                                   max_tokens=300, role="text")
        gen_ms = round((time.perf_counter() - g0) * 1000)
        models = {"generate": model}
        meta: dict = {"answer_prompt_version": ANSWER_PROMPT_VERSION, "context_unit_ids": sorted(allowed)}

        if raw.strip().strip(".").upper() == INSUFFICIENT or raw.strip().upper().startswith(INSUFFICIENT):
            return self._response(status="abstained", gen_ms=gen_ms, top=top, models=models, meta=meta,
                                  reason="the model found that the retrieved sources do not contain the answer",
                                  **common)
        text, valid, invalid = clean_citations(raw, allowed)
        if invalid:
            meta["invalid_citations"] = invalid
        if not valid:
            meta["uncited_answer"] = True
        return self._response(status="answered", gen_ms=gen_ms, top=top, answer_text=text, cited=set(valid),
                              models=models, meta=meta, **common)
