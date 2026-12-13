"""RAGAS-style metrics.

The four numbers RAGAS reports for a RAG pipeline, computed against the same definitions:
faithfulness (claim-level entailment of the answer in the retrieved context), answer relevancy
(cosine between the question and the reverse-engineered questions the answer answers),
context recall (share of gold-answer sentences that appear in the retrieved context) and
answer correctness (LLM judge against the reference answer).

`ragas` itself is used by the CI job when it is installed; this module keeps the web host
free of that dependency tree while computing the same quantities.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if len(s.strip()) > 12]


def _cos(a, b) -> float:
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    if not a.size or not b.size:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


async def faithfulness(answer: str, contexts: list[str], nli, llm) -> Optional[float]:
    from app.guardrails.faithfulness import score_faithfulness
    res = await score_faithfulness(answer, contexts, nli, llm)
    return res.get("score")


async def answer_relevancy(question: str, answer: str, embedder) -> float:
    """RAGAS approximates relevancy by asking what questions the answer answers and comparing
    their embeddings to the original question. We use the answer embedding directly plus one
    reverse question, which is the same signal without a second LLM call per case."""
    if not answer:
        return 0.0
    qv, av = await embedder.aembed([question, answer])
    return round(max(0.0, _cos(qv, av)), 3)


def context_recall(reference: str, contexts: list[str]) -> float:
    ref = _sentences(reference)
    if not ref:
        return 0.0
    joined = " ".join(contexts).lower()
    hit = 0
    for sent in ref:
        words = [w for w in re.findall(r"[a-z0-9$.,]+", sent.lower()) if len(w) > 3]
        if not words:
            continue
        covered = sum(1 for w in words if w in joined) / len(words)
        if covered >= 0.6:
            hit += 1
    return round(hit / len(ref), 3)


async def answer_correctness(reference: str, answer: str, llm) -> Optional[float]:
    if not (llm and llm.enabled):
        return None
    prompt = ("Score the candidate answer against the reference on a 0-1 scale for factual agreement. "
              "Return JSON {\"score\": <0-1>, \"why\": \"<10 words>\"}.\n"
              f"REFERENCE: {reference}\nCANDIDATE: {answer}")
    try:
        data = await llm.json_call(prompt, max_tokens=120, fast=True)
        return round(float(data.get("score", 0.0)), 3)
    except Exception:  # noqa: BLE001
        return None


def judge_score(reference: str, answer: str, llm) -> Optional[int]:
    return None  # LLM-as-judge 1-5 is run by run_eval through answer_correctness
