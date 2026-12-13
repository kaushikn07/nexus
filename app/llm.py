"""Thin LLM client: Gemini (free tier) with JSON-mode helpers and a deterministic offline stub."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

import httpx

log = logging.getLogger(__name__)

JSON_INSTRUCTION = "Respond with valid JSON only. No markdown fences, no commentary."


class LLM:
    def __init__(self, api_key: str, base_url: str, model: str, fast_model: str, timeout: float = 45.0,
                 thinking_budget: Optional[int] = 0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fast_model = fast_model
        self.timeout = timeout
        self.thinking_budget = thinking_budget
        self.calls = 0
        self.errors = 0

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    async def _post(self, model: str, payload: dict) -> dict:
        url = f"{self.base_url}/models/{model}:generateContent"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(url, params={"key": self.api_key}, json=payload)
            if r.status_code >= 400:
                raise RuntimeError(f"gemini {r.status_code}: {r.text[:300]}")
            return r.json()

    @staticmethod
    def _text(resp: dict) -> str:
        try:
            return "".join(p.get("text", "") for p in resp["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError):
            return ""

    async def complete(self, prompt: str, system: Optional[str] = None, max_tokens: int = 1024,
                       temperature: float = 0.2, fast: bool = False) -> str:
        if not self.enabled:
            raise RuntimeError("llm disabled")
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if self.thinking_budget is not None:
            # Gemini 3 spends part of the output budget on reasoning tokens, which truncated
            # answers and made the faithfulness judge unparseable; the demo wants latency and
            # complete sentences, so reasoning is switched off explicitly.
            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        self.calls += 1
        try:
            resp = await self._post(self.fast_model if fast else self.model, payload)
            return self._text(resp).strip()
        except Exception:
            self.errors += 1
            raise

    async def json_call(self, prompt: str, system: Optional[str] = None, max_tokens: int = 1024,
                        fast: bool = False) -> Any:
        text = await self.complete(f"{prompt}\n\n{JSON_INSTRUCTION}", system=system,
                                   max_tokens=max_tokens, temperature=0.0, fast=fast)
        return parse_json(text)

    def info(self) -> dict:
        return {"enabled": self.enabled, "model": self.model, "calls": self.calls, "errors": self.errors,
                "thinking_budget": self.thinking_budget}


def parse_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from model output: {text[:200]}")
