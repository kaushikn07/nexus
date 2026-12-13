"""PII detection and redaction.

Presidio's pattern recognizers are used when presidio-analyzer is importable. Its spaCy NER
engine is optional: on a 512MB free instance we run pattern recognizers only and say so in
/health, because loading en_core_web_sm alongside the ONNX embedder is what pushes the
process over the memory limit. When Presidio is absent, the same recognizers are covered by
the built-in patterns below so PII never reaches a log line either way.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)

PATTERNS = {
    "EMAIL_ADDRESS": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b"),
    "PHONE_NUMBER": re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)|\b\+?\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    "US_SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "IBAN_CODE": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
}

MASK = {"EMAIL_ADDRESS": "<EMAIL>", "PHONE_NUMBER": "<PHONE>", "CREDIT_CARD": "<CARD>",
        "US_SSN": "<SSN>", "PAN": "<PAN>", "AADHAAR": "<AADHAAR>", "IP_ADDRESS": "<IP>",
        "IBAN_CODE": "<IBAN>", "PERSON": "<PERSON>"}


def _dedupe(found: list[dict]) -> list[dict]:
    """Keep non-overlapping spans, preferring the longer match at the same start."""
    found = sorted(found, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    out: list[dict] = []
    for item in found:
        if out and item["start"] < out[-1]["end"]:
            continue
        out.append(item)
    return out


@dataclass
class PiiResult:
    entities: list[dict]
    redacted: str
    engine: str

    @property
    def found(self) -> bool:
        return bool(self.entities)


class PiiGuard:
    def __init__(self, prefer_presidio: bool = True):
        self.engine = "regex"
        self.analyzer = None
        if prefer_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine  # noqa: F401
                self.engine = "presidio-imported"
                self._build_analyzer()
            except Exception as exc:  # noqa: BLE001
                self.engine = "regex"
                log.info("presidio not importable (%s); using built-in recognizers", exc)

    def analyze(self, text: str, score_threshold: float = 0.5) -> PiiResult:
        found: list[dict] = []
        redacted = text or ""
        for name, rx in PATTERNS.items():
            for m in rx.finditer(text or ""):
                found.append({"type": name, "start": m.start(), "end": m.end(),
                              "score": 0.85, "text": m.group(0)})
        if self.engine.startswith("presidio"):
            found = self._merge_presidio(text, found, score_threshold)
        found = _dedupe(found)
        for item in sorted(found, key=lambda e: -e["start"]):
            redacted = redacted[:item["start"]] + MASK.get(item["type"], "<PII>") + redacted[item["end"]:]
        return PiiResult(entities=found, redacted=redacted, engine=self.engine)

    def _build_analyzer(self) -> None:
        """Presidio's pattern recognizers, without the spaCy NER engine."""
        try:
            from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern, RecognizerRegistry
            from presidio_analyzer.nlp_engine import NlpEngine

            class _NullNlp(NlpEngine):          # pattern recognizers never call into NLP
                def load(self) -> None: return None
                def is_loaded(self) -> bool: return True
                def process_text(self, text, language): return None
                def process_batch(self, texts, language, **kwargs): return []
                def get_supported_entities(self): return []
                def get_supported_languages(self): return ["en"]
                def is_stopword(self, word, language): return False
                def is_punct(self, word, language): return False
                def get_nlp(self, language): return None

            registry = RecognizerRegistry(supported_languages=["en"])
            for name in ("EmailRecognizer", "PhoneRecognizer", "CreditCardRecognizer",
                         "IpRecognizer", "IbanRecognizer", "UsSsnRecognizer"):
                try:
                    mod = __import__("presidio_analyzer", fromlist=[name])
                    registry.add_recognizer(getattr(mod, name)())
                except Exception:  # noqa: BLE001
                    continue
            self.analyzer = AnalyzerEngine(registry=registry, nlp_engine=_NullNlp(),
                                           supported_languages=["en"])
            self.engine = "presidio-patterns"
            log.info("presidio pattern recognizers ready")
        except Exception as exc:  # noqa: BLE001
            self.engine = "regex"
            log.info("presidio analyzer unavailable (%s); built-in recognizers only", exc)

    def _merge_presidio(self, text: str, found: list[dict], threshold: float) -> list[dict]:
        if self.analyzer is None:
            return found
        try:
            results = self.analyzer.analyze(text=text, language="en")
            for r in results:
                if r.score >= threshold:
                    found.append({"type": r.entity_type, "start": r.start, "end": r.end,
                                  "score": float(r.score), "text": text[r.start:r.end]})
        except Exception as exc:  # noqa: BLE001
            log.info("presidio analyze failed (%s)", exc)
        return found

    def info(self) -> dict:
        return {"engine": self.engine}
