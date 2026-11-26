"""Layer B answer correctness.

Two graders:
- `llm`    : an LLM judge (temperature 0, fixed versioned prompt) comparing the answer with the gold answer + context.
             Judgments are cached by (prompt version, model, question, gold answer, answer), so re-grading is free.
- `rubric` : deterministic key-fact matching (part numbers, numbers, yes/no) with no model calls.

The judge is a measurement aid, not ground truth: dump judgments for the human spot-check (E8.6).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from app.cache import CaptionCache, sha256_key
from app.config import Settings
from app.errors import UpstreamModelError
from app.openrouter import OpenRouterClient

JUDGE_PROMPT_VERSION = "v1"
JUDGE_PROMPT_V1 = """You are grading an answer from a maintenance-manual assistant against a reference answer.

Question: {question}

Reference answer: {gold_answer}

Reference context (from the manual): {context}

Assistant answer: {answer}

The assistant answer is CORRECT if it states the same key facts as the reference answer (part numbers, quantities,
names, yes/no decisions) and does not contradict it. Extra correct detail is fine. Ignore citation markers in
square brackets. Wording does not matter. An answer that says it cannot answer is NOT correct.
Reply with JSON only, no other text: {{"correct": true or false, "reason": "<one short sentence>"}}"""

_JSON = re.compile(r"\{.*\}", re.S)


@dataclass
class Judgment:
    correct: bool | None  # None = could not be graded (reason says why)
    reason: str
    grader: str
    model: str | None = None
    cached: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def parse_judgment(raw: str) -> tuple[bool | None, str]:
    m = _JSON.search(raw or "")
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj.get("correct"), bool):
                return obj["correct"], str(obj.get("reason", "")).strip()[:300]
        except (json.JSONDecodeError, AttributeError):
            pass
    low = (raw or "").strip().lower()
    if low.startswith(("true", "correct", "yes")):
        return True, "judge replied without JSON: " + raw.strip()[:200]
    if low.startswith(("false", "incorrect", "no")):
        return False, "judge replied without JSON: " + raw.strip()[:200]
    return None, "unparseable judge output: " + (raw or "").strip()[:200]


class LlmJudge:
    grader = "llm"

    def __init__(self, settings: Settings, client: OpenRouterClient) -> None:
        self.s = settings
        self.client = client
        self.model = settings.model_for_role("judge")
        self._cache = CaptionCache(settings.data_dir / "cache" / "judge")

    def _key(self, g: dict, answer: str) -> str:
        return sha256_key(JUDGE_PROMPT_VERSION, self.model, g["question"], g["answer"], answer)

    def is_cached(self, g: dict, answer: str) -> bool:
        return self._cache.get(self._key(g, answer)) is not None

    def judge(self, g: dict, answer: str) -> Judgment:
        key = self._key(g, answer)
        hit = self._cache.get(key)
        if hit is not None:
            return Judgment(hit["correct"], hit["reason"], self.grader, self.model, cached=True)
        prompt = JUDGE_PROMPT_V1.format(question=g["question"], gold_answer=g["answer"],
                                        context=(g.get("context") or "")[:3000], answer=answer)
        try:
            raw = self.client.chat(self.model, [{"role": "user", "content": prompt}], max_tokens=150,
                                   temperature=0.0, role="judge")
        except UpstreamModelError as e:
            return Judgment(None, f"judge call failed: {e.message}", self.grader, self.model)
        correct, reason = parse_judgment(raw)
        if correct is not None:
            self._cache.put(key, {"correct": correct, "reason": reason, "model": self.model,
                                  "prompt_version": JUDGE_PROMPT_VERSION, "raw": raw[:500]})
        return Judgment(correct, reason, self.grader, self.model)


# ---------------------------------------------------------------------------- rubric (no model calls)

_YES_NO = re.compile(r"^\s*(yes|no)\b", re.I)


def key_facts(gold_answer: str) -> list[str]:
    """Every token with a digit in the gold answer: part numbers, NSNs, quantities, sizes (e.g. 5/8-11)."""
    facts = []
    for raw in re.split(r"[\s,;:()\"'“”]+", gold_answer or ""):
        t = raw.strip(".-").upper()
        if any(c.isdigit() for c in t) and t not in facts:
            facts.append(t)
    return facts


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


class RubricJudge:
    grader = "rubric"
    model = None

    def judge(self, g: dict, answer: str) -> Judgment:
        facts = key_facts(g["answer"])
        yn = _YES_NO.match(g["answer"] or "")
        if not facts and not yn:
            return Judgment(None, "no key facts in the gold answer to match", self.grader)
        ans = _norm(answer)
        ans_tokens = set(key_facts(answer))
        # Short facts (quantities like "2") must appear as a whole token; long ones as a normalised substring.
        missing = [f for f in facts if (f not in ans_tokens if len(_norm(f)) <= 3 else _norm(f) not in ans)]
        if yn:
            want = yn.group(1).lower()
            got = _YES_NO.match(answer or "")
            if not got or got.group(1).lower() != want:
                missing.append(f"leading '{want}'")
        if missing:
            return Judgment(False, "missing key facts: " + ", ".join(missing), self.grader)
        return Judgment(True, f"all {len(facts) + (1 if yn else 0)} key facts present", self.grader)


def make_judge(kind: str, settings: Settings, client: OpenRouterClient | None) -> LlmJudge | RubricJudge:
    if kind == "rubric":
        return RubricJudge()
    if client is None:
        raise ValueError("the llm judge needs a model client")
    return LlmJudge(settings, client)
