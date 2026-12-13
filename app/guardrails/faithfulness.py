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

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
CITE_RE = re.compile(r"\[(\d{1,2})\]")


def split_claims(answer: str) -> list[str]:
    parts = [p.strip() for p in SENT_SPLIT.split(answer or "") if len(p.strip()) > 15]
    return parts[:12]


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


async def llm_judge(llm, claims: list[str], context: str) -> Optional[float]:
    if llm is None or not llm.enabled or not claims:
        return None
    prompt = (
        "Grade whether each sentence is supported by the CONTEXT. A sentence is supported if the "
        "context states it or clearly implies it; it is unsupported if the context is silent or "
        "contradicts it. Return JSON only: {\"verdicts\": [true, false, ...]} with exactly one "
        "boolean per sentence, in order.\n\n"
        f"CONTEXT:\n{context[:6000]}\n\nSENTENCES:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims)))
    try:
        data = await llm.json_call(prompt, max_tokens=300, fast=True)
        verdicts = data.get("verdicts") if isinstance(data, dict) else data
        if isinstance(verdicts, list) and verdicts:
            sup = sum(1 for v in verdicts if v is True or str(v).lower() in ("true", "yes", "1"))
            return max(0.0, min(1.0, sup / len(verdicts)))
        total = int(data.get("total") or len(claims))
        sup = int(data.get("supported") or 0)
        return max(0.0, min(1.0, sup / max(total, 1)))
    except Exception as exc:  # noqa: BLE001
        log.warning("judge failed: %s", exc)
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

    judge = await llm_judge(llm, claims, context)
    if judge is not None:
        return {"score": round(judge, 3), "claims": len(claims), "engine": "llm-judge", "unsupported": []}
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
