"""FastAPI surface: ingest, query, documents, system status, MCP tool manifest, metrics."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from app.agent.tools import manifest
from app.config import get_settings
from app.service import NexusService

settings = get_settings()

# ---- structured JSON logs (loguru when present, stdlib JSON otherwise) ----
try:
    from loguru import logger as _loguru

    _loguru.remove()
    _loguru.add(sys.stdout, serialize=True, level=os.getenv("LOG_LEVEL", "INFO"))
    log = _loguru
except Exception:  # noqa: BLE001
    class _JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            return json.dumps({"ts": time.time(), "level": record.levelname,
                               "msg": record.getMessage(), "logger": record.name})

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[handler])
    log = logging.getLogger("nexus")

QUERIES = Counter("nexus_queries_total", "Queries served", ["route", "cache"])
INGESTS = Counter("nexus_ingests_total", "Documents ingested", ["stage"])
LATENCY = Histogram("nexus_query_latency_ms", "Query latency", buckets=(50, 100, 250, 500, 1000, 2500, 5000, 10000))
FAITH = Histogram("nexus_faithfulness", "Faithfulness score", buckets=(0.25, 0.5, 0.6, 0.75, 0.85, 0.95, 1.0))

service: Optional[NexusService] = None
STATIC_DIR = Path(__file__).resolve().parents[2] / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = NexusService(settings)
    try:
        await service.start()
        log.info("nexus started: pg=%s neo4j=%s redis=%s llm=%s",
                 settings.pg_enabled, service.graph.enabled, service.cache.enabled, settings.llm_enabled)
    except Exception as exc:  # noqa: BLE001
        log.error("startup degraded: %s", exc)
    yield
    await service.stop()


app = FastAPI(title="Nexus", version=settings.app_version, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    doc_ids: Optional[list[int]] = None
    use_agent: Optional[bool] = None
    no_cache: bool = False


@app.get("/health")
async def health() -> dict:
    ok = bool(service and settings.pg_enabled)
    return {"status": "ok" if ok else "degraded", "version": settings.app_version,
            "stores": {"postgres": settings.pg_enabled,
                       "neo4j": bool(service and service.graph.enabled),
                       "redis": bool(service and service.cache.enabled)},
            "llm": settings.llm_enabled}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/system")
async def system():
    if not service:
        raise HTTPException(503, "starting")
    return await service.system_status()


@app.get("/api/documents")
async def documents():
    if not service:
        raise HTTPException(503, "starting")
    return {"documents": await service.documents()}


@app.get("/api/mcp/tools")
async def mcp_tools():
    return manifest()


@app.post("/api/query")
async def query(req: QueryRequest):
    if not service:
        raise HTTPException(503, "starting")
    with LATENCY.time():
        result = await service.query(req.question, req.doc_ids, req.use_agent, req.no_cache)
    QUERIES.labels(route=result.get("route", "?"), cache=result.get("cache", "?")).inc()
    score = ((result.get("guardrails") or {}).get("faithfulness") or {}).get("score")
    if score is not None:
        FAITH.observe(float(score))
    return result


@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...), company: str = Form(""), doc_type: str = Form("10-K"),
                 use_llm: bool = Form(True)):
    if not service:
        raise HTTPException(503, "starting")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "upload a PDF")
    tmp = Path("/tmp/nexus-uploads")
    tmp.mkdir(exist_ok=True)
    dest = tmp / Path(file.filename).name
    with open(dest, "wb") as fh:
        fh.write(await file.read())
    stages: list[dict] = []

    async def progress(stage: str, detail: str, extra: dict) -> None:
        stages.append({"stage": stage, "detail": detail, **extra})
        INGESTS.labels(stage=stage).inc()

    try:
        result = await service.ingestor.ingest(str(dest), company, doc_type, progress, use_llm)
    except Exception as exc:  # noqa: BLE001
        log.error("ingest failed: %s", exc)
        raise HTTPException(500, f"ingest failed: {exc}") from exc
    return {"doc_id": result.doc_id, "company": result.company, "fiscal_year": result.fiscal_year,
            "pages": result.pages, "sections": result.sections, "chunks": result.chunks,
            "metrics": result.metrics, "entities": result.entities,
            "hyde_questions": result.hyde_questions, "resumed_from": result.resumed_from,
            "seconds": round(result.seconds, 1), "stages": stages}


@app.delete("/api/documents/{doc_id}")
async def delete_doc(doc_id: int):
    if not service:
        raise HTTPException(503, "starting")
    await service.pg.execute("DELETE FROM documents WHERE doc_id=$1", doc_id)
    if service.graph.enabled:
        await service.graph.delete_filing(doc_id)
    return {"deleted": doc_id}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")
