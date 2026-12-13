"""Three-level Redis cache.

L1 exact      : hash(normalised question + scope + prompt version) -> whole answer
L2 semantic   : cosine(question embedding, recent cached question embeddings) >= threshold
L3 query plan : hash(question) -> classifier output (route, entities, metric hints)

Plus an embedding cache, which is the part that actually removes most repeat LLM calls
during ingestion and retrieval (HyDE queries, semantic cache lookups).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from typing import Any, Optional

import redis.asyncio as aioredis

log = logging.getLogger(__name__)

PROMPT_VERSION = "v2.0"
SEM_INDEX = "nx:sem:index"
SEM_PREFIX = "nx:sem:"


def norm(q: str) -> str:
    return " ".join((q or "").lower().split())


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Cache:
    """Thin, failure-tolerant wrapper: every method degrades to a miss if Redis is down."""

    def __init__(self, url: str, exact_ttl: int = 3600, sem_ttl: int = 3600,
                 plan_ttl: int = 21600, embed_ttl: int = 604800, sem_threshold: float = 0.95):
        self.url = url
        self.exact_ttl = exact_ttl
        self.sem_ttl = sem_ttl
        self.plan_ttl = plan_ttl
        self.embed_ttl = embed_ttl
        self.sem_threshold = sem_threshold
        self.r: Optional[aioredis.Redis] = None
        self.enabled = False
        self.last_error: Optional[str] = None

    async def connect(self) -> None:
        if not self.url:
            return
        try:
            self.r = aioredis.from_url(self.url, encoding="utf-8", decode_responses=True,
                                       socket_timeout=3, socket_connect_timeout=3, health_check_interval=30)
            await self.r.ping()
            self.enabled = True
            log.info("redis cache ready")
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.enabled = False
            log.warning("redis unavailable: %s", exc)

    async def close(self) -> None:
        if self.r:
            try:
                await self.r.aclose()
            except Exception:  # noqa: BLE001
                pass

    # ---------------- L1 exact ----------------
    def _exact_key(self, question: str, scope: list[int] | None) -> str:
        s = ",".join(str(x) for x in sorted(scope or []))
        return f"nx:exact:{h(norm(question) + '|' + s + '|' + PROMPT_VERSION)}"

    async def get_exact(self, question: str, scope: list[int] | None) -> Optional[dict]:
        if not self.enabled:
            return None
        try:
            raw = await self.r.get(self._exact_key(question, scope))
            if raw:
                await self.r.incr("nx:stats:hit:exact")
                return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
        return None

    async def put_exact(self, question: str, scope: list[int] | None, payload: dict) -> None:
        if not self.enabled:
            return
        try:
            await self.r.set(self._exact_key(question, scope), json.dumps(payload), ex=self.exact_ttl)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    # ---------------- L2 semantic ----------------
    async def get_semantic(self, embedding: list[float], scope: list[int] | None) -> Optional[dict]:
        if not self.enabled or not embedding:
            return None
        try:
            keys = await self.r.lrange(SEM_INDEX, 0, 199)
            best, best_score = None, 0.0
            for key in keys:
                raw = await self.r.get(key)
                if not raw:
                    continue
                item = json.loads(raw)
                if sorted(item.get("scope") or []) != sorted(scope or []):
                    continue
                score = cosine(embedding, item.get("embedding") or [])
                if score > best_score:
                    best, best_score = item, score
            if best and best_score >= self.sem_threshold:
                await self.r.incr("nx:stats:hit:semantic")
                best = dict(best)
                best["similarity"] = round(best_score, 4)
                return best
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
        return None

    async def put_semantic(self, question: str, embedding: list[float], scope: list[int] | None, payload: dict) -> None:
        if not self.enabled or not embedding:
            return
        try:
            key = SEM_PREFIX + h(norm(question) + "|" + ",".join(str(x) for x in sorted(scope or [])))
            item = {"question": question, "embedding": embedding, "scope": scope, "payload": payload,
                    "at": time.time()}
            await self.r.set(key, json.dumps(item), ex=self.sem_ttl)
            await self.r.lrem(SEM_INDEX, 0, key)
            await self.r.lpush(SEM_INDEX, key)
            await self.r.ltrim(SEM_INDEX, 0, 499)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    # ---------------- L3 query plan ----------------
    async def get_plan(self, question: str) -> Optional[dict]:
        if not self.enabled:
            return None
        try:
            raw = await self.r.get(f"nx:plan:{h(norm(question))}")
            if raw:
                await self.r.incr("nx:stats:hit:plan")
                return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
        return None

    async def put_plan(self, question: str, plan: dict) -> None:
        if not self.enabled:
            return
        try:
            await self.r.set(f"nx:plan:{h(norm(question))}", json.dumps(plan), ex=self.plan_ttl)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    # ---------------- embedding cache ----------------
    async def get_embedding(self, text: str) -> Optional[list[float]]:
        if not self.enabled:
            return None
        try:
            raw = await self.r.get(f"nx:emb:{h(text)}")
            if raw:
                await self.r.incr("nx:stats:hit:embedding")
                return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
        return None

    async def put_embedding(self, text: str, vec: list[float]) -> None:
        if not self.enabled:
            return
        try:
            await self.r.set(f"nx:emb:{h(text)}", json.dumps(vec), ex=self.embed_ttl)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    # ---------------- misc ----------------
    async def incr(self, key: str, amount: int = 1) -> None:
        if not self.enabled:
            return
        try:
            await self.r.incrby(key, amount)
        except Exception:  # noqa: BLE001
            pass

    async def get_json(self, key: str) -> Optional[Any]:
        if not self.enabled:
            return None
        try:
            raw = await self.r.get(key)
            return json.loads(raw) if raw else None
        except Exception:  # noqa: BLE001
            return None

    async def put_json(self, key: str, value: Any, ttl: int) -> None:
        if not self.enabled:
            return
        try:
            await self.r.set(key, json.dumps(value), ex=ttl)
        except Exception:  # noqa: BLE001
            pass

    async def stats(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "error": self.last_error}
        out = {"enabled": True}
        for level in ("exact", "semantic", "plan", "embedding"):
            try:
                out[level] = int(await self.r.get(f"nx:stats:hit:{level}") or 0)
            except Exception:  # noqa: BLE001
                out[level] = 0
        try:
            info = await self.r.info("memory")
            out["used_memory_human"] = info.get("used_memory_human")
        except Exception:  # noqa: BLE001
            pass
        try:
            out["semantic_index_size"] = int(await self.r.llen(SEM_INDEX))
        except Exception:  # noqa: BLE001
            out["semantic_index_size"] = 0
        return out
