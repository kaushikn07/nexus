"""Idempotent ingestion orchestrator.

Stages: parse -> chunk -> embed -> metrics -> graph -> index. Each stage writes its result and
advances documents.stage, so re-running on the same file resumes instead of duplicating: the
file hash is the identity, and every write is upsert-or-skip keyed on it.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Optional

from app.ingest.chunker import chunk_sections
from app.ingest.hyde import generate_questions
from app.ingest.metrics import extract_from_sections, extract_with_llm, merge_rows
from app.ingest.parser import parse_pdf
from app.stores.pg import PgStore

log = logging.getLogger(__name__)

Progress = Callable[[str, str, dict], Awaitable[None]]

ENTITY_RX = re.compile(r"\b([A-Z][A-Za-z&.\-]+(?:\s+[A-Z][A-Za-z&.\-]+){0,3})\b")
RISK_RX = re.compile(r"\b(competition|interest rate|regulatory|cyber|credit risk|liquidity|inflation|"
                     r"litigation|supply chain|foreign exchange|capital)\b", re.I)
STOPWORDS = {"the", "this", "that", "these", "those", "our", "we", "us", "and", "for", "with",
             "item", "part", "table", "page", "company", "annual", "report", "form"}


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guess_company(filename: str, first_page_text: str = "") -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    m = re.search(r"([A-Z][A-Za-z&.\- ]{2,40}?)(?:\s+(?:10-?K|10-?Q|annual|20\d{2}))", stem, re.I)
    if m:
        return m.group(1).strip()
    head = (first_page_text or "")[:400]
    for line in head.splitlines():
        line = line.strip()
        if 3 < len(line) < 60 and line.upper() == line and re.search(r"[A-Z]{3}", line):
            return line.title()
    return stem.split()[0].title() if stem else "Unknown"


def guess_year(text: str) -> Optional[int]:
    years = [int(y) for y in re.findall(r"\b(20[0-2]\d)\b", (text or "")[:5000])]
    return max(years) if years else None


def extract_entities(sections: list[dict], limit: int = 60) -> list[dict]:
    counts: dict[str, dict] = {}
    for sec in sections:
        text = sec.get("text") or ""
        for m in ENTITY_RX.finditer(text[:20000]):
            name = m.group(1).strip(" .,")
            if len(name) < 4 or name.lower() in STOPWORDS:
                continue
            if name.isupper() and len(name) > 6:
                name = name.title()
            rec = counts.setdefault(name, {"name": name, "type": "ORG", "count": 0,
                                           "section_id": sec.get("section_id")})
            rec["count"] += 1
        for m in RISK_RX.finditer(text):
            key = m.group(1).title()
            rec = counts.setdefault(f"Risk: {key}", {"name": f"Risk: {key}", "type": "RISK_FACTOR",
                                                     "count": 0, "section_id": sec.get("section_id")})
            rec["count"] += 1
    ranked = sorted(counts.values(), key=lambda r: -r["count"])[:limit]
    return [r for r in ranked if r["count"] >= 2]


@dataclass
class IngestResult:
    doc_id: int
    company: str
    fiscal_year: Optional[int]
    pages: int
    sections: int
    chunks: int
    metrics: int
    entities: int
    hyde_questions: int
    resumed_from: str
    seconds: float


class Ingestor:
    def __init__(self, pg: PgStore, graph, embedder, llm, cache):
        self.pg, self.graph, self.embedder, self.llm, self.cache = pg, graph, embedder, llm, cache

    async def _stage(self, doc_id: int, stage: str, detail: str = "", progress: Optional[Progress] = None) -> None:
        await self.pg.execute("UPDATE documents SET stage=$2, stage_detail=$3 WHERE doc_id=$1",
                              doc_id, stage, detail)
        if progress:
            await progress(stage, detail, {"doc_id": doc_id})

    async def ingest(self, path: str, company: str = "", doc_type: str = "10-K",
                     progress: Optional[Progress] = None, use_llm: bool = True) -> IngestResult:
        started = time.time()
        sha = file_hash(path)
        existing = await self.pg.fetchrow("SELECT * FROM documents WHERE sha256=$1", sha)
        resumed_from = "new"
        if existing:
            doc_id = existing["doc_id"]
            resumed_from = existing["stage"] or "uploaded"
            if existing["stage"] in ("indexed", "graph") and existing["chunk_count"]:
                await self._stage(doc_id, "indexed", "already ingested; skipped", progress)
                return IngestResult(doc_id, existing["company"], existing["fiscal_year"],
                                    existing["page_count"], existing["section_count"],
                                    existing["chunk_count"], existing["metric_count"], 0, 0,
                                    resumed_from, time.time() - started)
            await self.pg.execute("DELETE FROM chunks WHERE doc_id=$1", doc_id)
            await self.pg.execute("DELETE FROM sections WHERE doc_id=$1", doc_id)
            await self.pg.execute("DELETE FROM financial_metrics WHERE doc_id=$1", doc_id)
            await self.pg.execute("DELETE FROM hypothetical_questions WHERE doc_id=$1", doc_id)
            await self._stage(doc_id, "parsed", f"re-running from {resumed_from}", progress)
        else:
            doc_id = await self.pg.fetchval(
                """INSERT INTO documents (company, filename, sha256, doc_type, stage)
                   VALUES ($1,$2,$3,$4,'uploaded') RETURNING doc_id""",
                company or Path(path).stem, Path(path).name, sha, doc_type)

        # ---- parse
        parsed = parse_pdf(path)
        company = company or guess_company(Path(path).name, parsed.sections[0].text if parsed.sections else "")
        year = guess_year(parsed.markdown)
        await self.pg.execute("UPDATE documents SET company=$2, fiscal_year=$3, page_count=$4 WHERE doc_id=$1",
                              doc_id, company, year, parsed.page_count)
        section_ids: list[dict] = []
        for sec in parsed.sections:
            sid = await self.pg.fetchval(
                """INSERT INTO sections (doc_id, heading, heading_level, seq, content_type,
                                         page_start, page_end, text, token_count)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING section_id""",
                doc_id, sec.heading, sec.heading_level, sec.seq, sec.content_type,
                sec.page_start, sec.page_end, sec.text, max(1, len(sec.text.split())))
            section_ids.append({"section_id": sid, "heading": sec.heading, "seq": sec.seq,
                                "content_type": sec.content_type, "page_start": sec.page_start,
                                "page_end": sec.page_end, "text": sec.text})
        await self.pg.execute("UPDATE documents SET section_count=$2 WHERE doc_id=$1", doc_id, len(section_ids))
        await self._stage(doc_id, "parsed", f"{len(section_ids)} sections, {parsed.page_count} pages", progress)

        # ---- chunk (hierarchical), bulk-written so Neon round trips do not dominate
        from app.ingest.parser import ParsedSection
        flat = [ParsedSection(s["heading"], 1, s["seq"], s["content_type"], s["page_start"],
                              s["page_end"], s["text"]) for s in section_ids]
        chunks = chunk_sections(flat)
        sec_key = {(s["heading"], s["page_start"]): s["section_id"] for s in section_ids}
        rows = [(doc_id, sec_key.get((c.heading, c.page)), c.level, c.ordinal, c.text,
                 c.token_count, c.page, c.heading, c.parent_ordinal) for c in chunks]
        await self.pg.executemany(
            """INSERT INTO chunks (doc_id, section_id, level, ordinal, text, token_count, page, heading)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8)""",
            [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for r in rows])
        id_by_ord = {r["ordinal"]: r["chunk_id"] for r in
                     await self.pg.fetch("SELECT chunk_id, ordinal FROM chunks WHERE doc_id=$1", doc_id)}
        links = [(id_by_ord[r[3]], id_by_ord[r[8]]) for r in rows
                 if r[2] == 1 and r[8] is not None and r[8] in id_by_ord and r[3] in id_by_ord]
        if links:
            await self.pg.executemany("UPDATE chunks SET parent_chunk_id=$2 WHERE chunk_id=$1", links)
        chunk_ids = [cid for ord_, cid in id_by_ord.items()]
        await self.pg.execute("UPDATE documents SET chunk_count=$2 WHERE doc_id=$1", doc_id, len(chunk_ids))
        await self._stage(doc_id, "chunked", f"{len(chunk_ids)} chunks ({len(links)} parent links)", progress)

        # ---- embed + hyde
        child_rows = await self.pg.fetch(
            "SELECT chunk_id, text FROM chunks WHERE doc_id=$1 AND level=1 ORDER BY chunk_id", doc_id)
        texts = [r["text"] for r in child_rows]
        vectors = await self.embedder.aembed(texts)
        await self.pg.executemany(
            "UPDATE chunks SET embedding=$2::vector WHERE chunk_id=$1",
            [(r["chunk_id"], PgStore.vec(v)) for r, v in zip(child_rows, vectors)])
        hyde_count = 0
        if use_llm and self.llm and self.llm.enabled:
            hq_rows: list[tuple] = []
            for r in child_rows[:40]:
                qs = await generate_questions(self.llm, r["text"], n=4)
                if not qs:
                    continue
                qvecs = await self.embedder.aembed(qs)
                for q, qv in zip(qs, qvecs):
                    hq_rows.append((r["chunk_id"], doc_id, q, PgStore.vec(qv)))
            if hq_rows:
                await self.pg.executemany(
                    """INSERT INTO hypothetical_questions (chunk_id, doc_id, question, embedding)
                       VALUES ($1,$2,$3,$4::vector)""", hq_rows)
                hyde_count = len(hq_rows)
        await self._stage(doc_id, "embedded", f"{len(vectors)} vectors, {hyde_count} hyde questions", progress)

        # ---- metrics
        rule_rows = extract_from_sections(section_ids, company, year)
        llm_rows = []
        if use_llm and self.llm and self.llm.enabled:
            llm_rows = await extract_with_llm(self.llm, section_ids, company, year)
        rows_m = merge_rows(rule_rows, llm_rows)
        if rows_m:
            await self.pg.executemany(
                """INSERT INTO financial_metrics (doc_id, section_id, company, fiscal_year, period,
                        metric, label, value, unit, scale, page, method, snippet)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)""",
                [(doc_id, r.get("section_id"), company, year, r.get("period", "FY"), r["metric"],
                  r.get("label"), r.get("value"), r.get("unit", "USD"), r.get("scale", 1),
                  r.get("page"), r.get("method"), r.get("snippet")) for r in rows_m])
        await self.pg.execute("UPDATE documents SET metric_count=$2 WHERE doc_id=$1", doc_id, len(rows_m))
        await self._stage(doc_id, "extracted", f"{len(rows_m)} metrics ({len(rule_rows)} rule, {len(llm_rows)} llm)", progress)

        # ---- graph
        entities = extract_entities(section_ids)
        graph_counts = {}
        if self.graph and self.graph.enabled:
            await self.graph.delete_filing(doc_id)
            graph_counts = await self.graph.write_filing(
                {"doc_id": doc_id, "company": company, "fiscal_year": year, "doc_type": doc_type,
                 "filename": Path(path).name, "page_count": parsed.page_count},
                section_ids,
                [{"metric": r["metric"], "value": float(r["value"]) if r.get("value") is not None else None,
                  "unit": r.get("unit"), "period": r.get("period"), "page": r.get("page")} for r in rows_m],
                entities)
        await self._stage(doc_id, "graph", f"{len(entities)} entities, {graph_counts.get('relationships', 0)} rels", progress)

        await self._stage(doc_id, "indexed", "ready", progress)
        return IngestResult(doc_id, company, year, parsed.page_count, len(section_ids), len(chunk_ids),
                            len(rows_m), len(entities), hyde_count, resumed_from, time.time() - started)
