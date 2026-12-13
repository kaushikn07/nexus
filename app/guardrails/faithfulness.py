"""Output guard: citation verification, faithfulness scoring, confidence band.

Faithfulness is the fraction of answer sentences the cited context actually entails. The
primary scorer is a DeBERTa NLI cross-encoder called through the Hugging Face Inference API
(no torch in the web process); a Gemini judge is the fallback; when neither is reachable the
answer is marked "unverified" rather than silently passing the gate.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

import httpx

log = logging.getLogger(__name__)

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
CITE_RE = re.compile(r"\[(\d{1,2})\]")

# Abbreviations that end with a full stop but not a sentence: splitting on them used to hand the
# judge fragments like "Berkshire maintains a cash and U.S." which no context can support, so
# every grounded answer scored 0.0.
ABBREVIATIONS = {"u.s", "u.s.a", "inc", "co", "corp", "ltd", "llc", "plc", "mr", "mrs", "ms", "dr",
                 "st", "no", "vs", "etc", "approx", "fig", "al", "jr", "sr", "jan", "feb", "mar",
                 "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "n.a", "s.a"}


def _ends_abbreviation(chunk: str) -> bool:
    token = re.split(r"[\s(]", chunk.strip())[-1].rstrip(".!?").lower()
    if token in ABBREVIATIONS:
        return True
    return bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]", token))


BULLET = re.compile(r"^\s*(?:[*\-\u2022\u2023\u25cf]|\d+[.)])\s+", re.M)


def split_claims(answer: str) -> list[str]:
    """Sentences the judge can actually grade.

    Bullets become separate claims (a five-item list was one giant unverifiable sentence and
    scored 0.0), citation markers are stripped, abbreviations stay inside their sentence, and a
    truncated tail is dropped rather than judged.
    """
    text = BULLET.sub("\n", CITE_RE.sub("", answer or ""))
    claims: list[str] = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"\s+", " ", line.replace("**", "")).strip().strip("*").strip()
        # a bullet's short label ("Railroad:") is formatting, not a claim about the source
        head, sep, rest = line.partition(":")
        if sep and len(head) <= 40 and len(rest.strip()) > 15:
            line = rest.strip()
        if len(line) < 15:
            continue
        parts, start = [], 0
        for m in SENT_SPLIT.finditer(line):
            chunk = line[start:m.start()]
            if _ends_abbreviation(chunk):
                continue
            parts.append(chunk.strip())
            start = m.end()
        parts.append(line[start:].strip())
        single = len(parts) == 1
        for p in parts:
            if len(p) <= 15:
                continue
            if p.endswith((".", "!", "?")) or (single and len(p.split()) > 3):
                claims.append(p)
    return claims[:12]


def cited_numbers(answer: str) -> list[str]:
    return re.findall(r"\$?\d[\d,]*\.?\d*\s?(?:%|billion|million|bn|m\b|B\b)?", answer or "")


class NliScorer:
    def __init__(self, hf_token: str = "", model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"):
        self.hf_token = hf_token
        self.model = model
        self.engine = "hf-deberta-nli" if hf_token else "unavailable"

    async def entail(self, premise: str, hypothesis: str) -> Optional[float]:
        if not self.hf_token:
            return None
        url = f"https://api-inference.huggingface.co/models/{self.model}"
        payload = {"inputs": premise[:1800], "parameters": {"candidate_labels": ["entailment", "neutral", "contradiction"]}}
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.post(url, headers={"Authorization": f"Bearer {self.hf_token}"}, json=payload)
                if r.status_code >= 400:
                    log.warning("nli %s: %s", r.status_code, r.text[:160])
                    return None
                data = r.json()
                if isinstance(data, dict) and "scores" in data:
                    pairs = dict(zip(data["labels"], data["scores"]))
                    return float(pairs.get("entailment", 0.0))
                if isinstance(data, list) and data and isinstance(data[0], list):
                    for item in data[0]:
                        if item.get("label", "").lower().startswith("entail"):
                            return float(item["score"])
        except Exception as exc:  # noqa: BLE001
            log.warning("nli call failed: %s", exc)
        return None


JUDGE_PROMPT = (
    "Grade whether each numbered sentence is supported by the CONTEXT. A sentence is supported "
    "if the context states it or clearly implies it; it is unsupported if the context is silent "
    "or contradicts it. Return JSON only: {\"verdicts\": {\"1\": true, \"2\": false, ...}} with "
    "exactly one entry per sentence number."
)


def _verdict_map(data) -> dict[int, bool]:
    """Accept both the index-keyed object and the older list form."""
    verdicts = data.get("verdicts") if isinstance(data, dict) else data
    out: dict[int, bool] = {}
    if isinstance(verdicts, dict):
        for k, v in verdicts.items():
            try:
                out[int(str(k).strip().rstrip("."))] = (v is True or str(v).strip().lower() in
                                                        ("true", "yes", "1", "supported"))
            except ValueError:
                continue
    elif isinstance(verdicts, list):
        for i, v in enumerate(verdicts, start=1):
            out[i] = (v is True or str(v).strip().lower() in ("true", "yes", "1", "supported"))
    elif isinstance(data, dict) and ("total" in data or "supported" in data):
        total = int(data.get("total") or 0)
        sup = int(data.get("supported") or 0)
        for i in range(1, total + 1):
            out[i] = i <= sup
    return out


async def llm_judge(llm, claims: list[str], context: str) -> Optional[dict]:
    """Per-sentence verdicts from the fallback judge, or None when it cannot be trusted."""
    if llm is None or not llm.enabled or not claims:
        return None
    prompt = (f"{JUDGE_PROMPT}\n\nCONTEXT:\n{context[:6000]}\n\nSENTENCES:\n"
              + "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1)))
    for attempt in (1, 2):
        try:
            data = await llm.json_call(prompt, max_tokens=300, fast=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("judge failed (attempt %s): %s", attempt, exc)
            continue
        verdicts = _verdict_map(data)
        if not verdicts:
            continue
        missing = [i for i in range(1, len(claims) + 1) if i not in verdicts]
        if missing and len(verdicts) * 2 < len(claims):
            # The judge answered a different number of sentences than it was given; one retry,
            # then refuse to score rather than report a number we cannot stand behind.
            continue
        supported = sum(1 for i in range(1, len(claims) + 1) if verdicts.get(i))
        unsupported = [claims[i - 1] for i in range(1, len(claims) + 1) if not verdicts.get(i)]
        return {"score": max(0.0, min(1.0, supported / len(claims))),
                "claims": len(claims), "unsupported": unsupported[:6]}
    return None


async def score_faithfulness(answer: str, contexts: list[str], nli: NliScorer, llm) -> dict:
    claims = split_claims(answer)
    if not claims:
        return {"score": None, "claims": 0, "engine": "none", "unsupported": []}
    context = "\n\n".join(contexts)[:8000]

    if nli.engine != "unavailable":
        scores, unsupported = [], []
        for claim in claims[:6]:
            s = await nli.entail(context, claim)
            if s is None:
                break
            scores.append(s)
            if s < 0.5:
                unsupported.append(claim)
        if scores:
            return {"score": round(sum(scores) / len(scores), 3), "claims": len(scores),
                    "engine": nli.engine, "unsupported": unsupported}

    judged = await llm_judge(llm, claims, context)
    if judged is not None:
        return {"score": round(judged["score"], 3), "claims": judged["claims"],
                "engine": "llm-judge", "unsupported": judged["unsupported"]}
    return {"score": None, "claims": len(claims), "engine": "unverified", "unsupported": []}


def verify_citations(answer: str, sources: list[dict]) -> dict:
    """Every [n] marker must resolve to a source, and every number in the answer must appear
    in at least one cited snippet."""
    marks = [int(m) for m in CITE_RE.findall(answer or "")]
    valid = {s["n"] for s in sources}
    dangling = sorted({m for m in marks if m not in valid})
    cited_text = " ".join(s.get("snippet", "") for s in sources if s["n"] in marks)
    missing_numbers = []
    for num in cited_numbers(answer):
        clean = num.replace(",", "").strip()
        if len(clean) < 2:
            continue
        if clean not in cited_text.replace(",", ""):
            missing_numbers.append(num.strip())
    return {"citations": len(marks), "dangling": dangling,
            "numbers_without_source": missing_numbers[:6],
            "ok": not dangling and not missing_numbers}


def confidence_band(score: Optional[float], citation_ok: bool) -> str:
    if score is None:
        return "Uncertain"
    if score >= 0.85 and citation_ok:
        return "High"
    if score >= 0.75:
        return "Medium"
    if score >= 0.5:
        return "Low"
    return "Uncertain"
