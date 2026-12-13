"""Nexus service: owns the stores and runs the query pipeline end to end.

Query flow
  guard input -> L1 exact cache -> classify (L3 plan cache) -> paths in parallel ->
  RRF fuse -> optional ReAct loop for multi-hop -> synthesise -> output guards ->
  L2 semantic cache write -> log.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Optional

from app.agent.react import ReActAgent
from app.config import Settings
from app.guardrails.pipeline import GuardPipeline
from app.ingest.embedder import Embedder
from app.ingest.pipeline import Ingestor
from app.llm import LLM
from app.retrieval.answer import synthesize
from app.retrieval.classifier import QueryPlan, classify
from app.retrieval.paths import (Evidence, bm25_search, dense_search, graph_search,
                                 hyde_search, rrf, sql_search)
from app.stores.cache import Cache
from app.stores.neo import GraphStore
from app.stores.pg import PgStore

log = logging.getLogger(__name__)


class NexusService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.pg = PgStore(settings.database_url)
        self.graph = GraphStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password,
                                settings.neo4j_database)
        self.cache = Cache(settings.redis_url, settings.exact_cache_ttl, settings.semantic_cache_ttl,
                           settings.plan_cache_ttl, settings.embed_cache_ttl,
                           settings.semantic_cache_threshold)
        self.embedder = Embedder(settings.embed_dir,
                                 settings.embed_dim, self.cache, settings.embed_fallback)
        self.llm = LLM(settings.gemini_api_key, settings.gemini_base_url, settings.llm_model,
                       settings.llm_model_fast)
        self.guards = GuardPipeline(settings, self.llm)
        self.ingestor = Ingestor(self.pg, self.graph, self.embedder, self.llm, self.cache)
        self.agent = ReActAgent(self.pg, self.graph, self.cache, self.embedder, self.llm,
                                settings.max_react_steps)
        self.started_at = time.time()
        self.latencies: list[float] = []

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self.settings.pg_enabled:
            await self.pg.connect()
            await self.pg.init_schema()
        await self.cache.connect()
        await self.graph.connect()
        if self.embedder is not None:
            try:
                self.embedder.load()
            except Exception as exc:  # noqa: BLE001
                log.warning("embedder warm-up failed: %s", exc)

    async def stop(self) -> None:
        await self.pg.close()
        await self.cache.close()
        await self.graph.close()

    # ------------------------------------------------------------------ helpers
    async def documents(self) -> list[dict]:
        rows = await self.pg.fetch(
            """SELECT doc_id, company, fiscal_year, doc_type, filename, page_count, section_count,
                      chunk_count, metric_count, stage, stage_detail, ingested_at
               FROM documents ORDER BY doc_id DESC""")
        return [dict(r) for r in rows]

    async def system_status(self) -> dict:
        docs = await self.documents()
        counts = {"documents": len(docs), "chunks": 0, "metrics": 0, "sections": 0, "hyde": 0}
        if self.settings.pg_enabled:
            row = await self.pg.fetchrow(
                """SELECT (SELECT count(*) FROM chunks WHERE level=1) AS chunks,
                          (SELECT count(*) FROM sections) AS sections,
                          (SELECT count(*) FROM financial_metrics) AS metrics,
                          (SELECT count(*) FROM hypothetical_questions) AS hyde""")
            counts.update({k: int(row[k] or 0) for k in counts if k in row})
        graph_counts = await self.graph.counts() if self.graph.enabled else {"nodes": 0, "relationships": 0}
        lat = sorted(self.latencies[-200:])
        pct = lambda p: round(lat[min(len(lat) - 1, int(len(lat) * p))], 1) if lat else None
        return {
            "version": self.settings.app_version,
            "uptime_s": round(time.time() - self.started_at),
            "stores": {
                "postgres_pgvector": {"enabled": self.settings.pg_enabled, **counts},
                "neo4j": {"enabled": self.graph.enabled, **graph_counts},
                "redis": await self.cache.stats(),
            },
            "models": {"embedder": self.embedder.info(), "llm": self.llm.info(),
                       "guardrails": self.guards.info()},
            "latency_ms": {"n": len(lat), "p50": pct(0.5), "p95": pct(0.95)},
            "documents": docs,
        }

    # ------------------------------------------------------------------ query
    async def query(self, question: str, doc_scope: Optional[list[int]] = None,
                    use_agent: Optional[bool] = None, no_cache: bool = False) -> dict:
        t0 = time.perf_counter()
        docs = await self.documents()
        report, redacted = await self.guards.check_input(question, has_docs=bool(docs))
        if report.blocked:
            return self._finish(question, redacted, {
                "answer": f"I can't answer that: {report.reason}.",
                "sources": [], "route": "blocked", "paths": [], "cache": "miss",
                "guardrails": report.as_dict(), "evidence": 0, "mode": "blocked"}, t0)

        scope = doc_scope or None
        if not no_cache:
            hit = await self.cache.get_exact(question, scope)
            if hit:
                hit["cache"] = "exact"
                hit["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                await self._log(question, redacted, hit)
                self.latencies.append(hit["latency_ms"])
                return hit

        embedding = await self.embedder.embed_one(question)
        if not no_cache:
            sem = await self.cache.get_semantic(embedding, scope)
            if sem:
                payload = sem["payload"]
                payload["cache"] = "semantic"
                payload["cache_similarity"] = sem.get("similarity")
                payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                await self._log(question, redacted, payload)
                self.latencies.append(payload["latency_ms"])
                return payload

        plan = await classify(question, docs, self.llm, None if no_cache else self.cache)
        if plan.category == "out-of-scope":
            report.blocked = True
            report.reason = "question is outside the indexed financial documents"
            return self._finish(question, redacted, {
                "answer": "That question is outside the indexed filings. Ask about a company, "
                          "figure, risk factor or filing in the library.",
                "sources": [], "route": plan.category, "paths": [], "cache": "miss",
                "guardrails": report.as_dict(), "evidence": 0, "mode": "scope-block"}, t0)

        evidence, per_path = await self._retrieve(question, plan, scope, embedding)

        trace = None
        if use_agent or (plan.category == "multi-hop" and use_agent is not False):
            trace = await self.agent.run(question, plan, scope, seed=evidence)
            if trace.evidence:
                evidence = trace.evidence

        synth = await synthesize(self.llm, question, evidence, plan)
        report = await self.guards.check_output(synth["answer"], synth["sources"], report)
        payload = {
            "answer": synth["answer"],
            "sources": synth["sources"],
            "route": plan.category,
            "paths": plan.paths,
            "per_path": per_path,
            "plan": plan.to_dict(),
            "cache": "miss",
            "guardrails": report.as_dict(),
            "gate_passed": self.guards.gate_passed(report),
            "evidence": len(evidence),
            "mode": synth["mode"],
            "trace": trace.as_dict() if trace else None,
        }
        payload = self._finish(question, redacted, payload, t0)
        if not no_cache:
            await self.cache.put_exact(question, scope, payload)
            await self.cache.put_semantic(question, embedding, scope, payload)
        await self._log(question, redacted, payload)
        return payload

    async def _retrieve(self, question: str, plan: QueryPlan, scope, embedding) -> tuple[list[Evidence], dict]:
        s = self.settings
        jobs: dict[str, asyncio.Future] = {}
        if "dense" in plan.paths:
            jobs["dense"] = dense_search(self.pg, embedding, scope, s.top_k_dense)
            jobs["hyde"] = hyde_search(self.pg, embedding, scope, 4)
        if "keyword" in plan.paths:
            jobs["keyword"] = bm25_search(self.pg, self.cache, question, scope, s.top_k_keyword)
        if "graph" in plan.paths and self.graph.enabled:
            jobs["graph"] = graph_search(self.pg, self.graph, plan, question, scope, s.top_k_graph)
        if "sql" in plan.paths:
            jobs["sql"] = sql_search(self.pg, plan, question, scope, s.top_k_sql)
        if not jobs:
            jobs["dense"] = dense_search(self.pg, embedding, scope, s.top_k_dense)

        names = list(jobs)
        results = await asyncio.gather(*[jobs[n] for n in names], return_exceptions=True)
        rankings: dict[str, list[Evidence]] = {}
        per_path: dict[str, int] = {}
        for name, res in zip(names, results):
            if isinstance(res, Exception):
                log.warning("path %s failed: %s", name, res)
                per_path[name] = 0
                continue
            rankings[name] = res
            per_path[name] = len(res)
        weights = {"dense": 1.0, "hyde": 0.8, "keyword": 0.9, "graph": 1.1, "sql": 1.0}
        fused = rrf(rankings, s.rrf_k, weights)
        return fused, per_path

    def _finish(self, question: str, redacted: str, payload: dict, t0: float) -> dict:
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        payload["question"] = question
        self.latencies.append(payload["latency_ms"])
        return payload

    async def _log(self, question: str, redacted: str, payload: dict) -> None:
        if not self.settings.pg_enabled:
            return
        try:
            await self.pg.execute(
                """INSERT INTO query_logs (question, redacted, route, paths, cache_level, latency_ms,
                                           faithfulness, guardrail, answer_chars)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)""",
                question[:2000], redacted[:2000], payload.get("route"), payload.get("paths") or [],
                payload.get("cache"), int(payload.get("latency_ms") or 0),
                (payload.get("guardrails") or {}).get("faithfulness", {}).get("score"),
                json.dumps((payload.get("guardrails") or {}).get("confidence")),
                len(payload.get("answer") or ""))
        except Exception as exc:  # noqa: BLE001
            log.warning("query log failed: %s", exc)
