"""End-to-end guardrail pipeline: input gates, then output gates, with one repair attempt."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.guardrails.faithfulness import (NliScorer, confidence_band, score_faithfulness,
                                        verify_citations)
from app.guardrails.injection import in_scope, scan
from app.guardrails.pii import PiiGuard

log = logging.getLogger(__name__)


@dataclass
class GuardReport:
    blocked: bool = False
    reason: str = ""
    pii: dict = field(default_factory=dict)
    injection: dict = field(default_factory=dict)
    citations: dict = field(default_factory=dict)
    faithfulness: dict = field(default_factory=dict)
    confidence: str = "Uncertain"
    repaired: bool = False

    def as_dict(self) -> dict:
        return {"blocked": self.blocked, "reason": self.reason, "pii": self.pii,
                "injection": self.injection, "citations": self.citations,
                "faithfulness": self.faithfulness, "confidence": self.confidence,
                "repaired": self.repaired}


class GuardPipeline:
    def __init__(self, settings, llm):
        self.pii = PiiGuard(prefer_presidio=True)
        self.nli = NliScorer(settings.hf_token, settings.nli_model)
        self.gate = settings.faithfulness_gate
        self.llm = llm

    async def check_input(self, question: str, has_docs: bool) -> tuple[GuardReport, str]:
        report = GuardReport()
        pii = self.pii.analyze(question)
        report.pii = {"engine": pii.engine, "count": len(pii.entities),
                      "types": sorted({e["type"] for e in pii.entities})}
        inj = scan(question)
        report.injection = inj
        if inj["blocked"]:
            report.blocked = True
            report.reason = "prompt-injection pattern in the question"
            return report, pii.redacted
        if not in_scope(question, has_docs):
            report.blocked = True
            report.reason = "question is outside the indexed financial documents" if has_docs \
                else "no documents are indexed yet"
            return report, pii.redacted
        return report, pii.redacted

    async def check_output(self, answer: str, sources: list[dict], report: GuardReport) -> GuardReport:
        report.citations = verify_citations(answer, sources)
        faith = await score_faithfulness(answer, [s.get("snippet", "") for s in sources], self.nli, self.llm)
        report.faithfulness = faith
        report.confidence = confidence_band(faith.get("score"), report.citations.get("ok", False))
        return report

    def gate_passed(self, report: GuardReport) -> bool:
        score = report.faithfulness.get("score")
        if score is None:
            return report.citations.get("ok", False)
        return score >= self.gate and not report.citations.get("dangling")

    def info(self) -> dict:
        return {"pii": self.pii.info(), "nli": self.nli.engine, "gate": self.gate}
