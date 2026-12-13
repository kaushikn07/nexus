"""HyDE: pre-generate 3-5 hypothetical questions per chunk.

A user question rarely looks like filing prose. Storing questions the chunk *would* answer
and embedding them alongside the chunk closes that gap, and it is done once at ingest time
so query latency does not pay for it.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

HYDE_PROMPT = """You are building a retrieval index over SEC filings.
Read the excerpt and write {n} short questions an analyst might ask that this excerpt answers.
Rules: each question must be answerable from the excerpt alone; use company/metric names when
present; no yes/no questions; no preamble. Return JSON: {{"questions": ["...", "..."]}}
Excerpt:
---
{text}
---"""


async def generate_questions(llm, text: str, n: int = 4) -> list[str]:
    if llm is None or not llm.enabled or not text.strip():
        return []
    try:
        data = await llm.json_call(HYDE_PROMPT.format(n=n, text=text[:4000]), max_tokens=400, fast=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("hyde failed: %s", exc)
        return []
    qs = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(qs, list):
        return []
    out = []
    for q in qs[:n]:
        if isinstance(q, str) and 8 < len(q) < 200:
            out.append(q.strip())
    return out
