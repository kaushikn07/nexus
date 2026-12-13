"""The four retrieval paths plus RRF fusion.

Each path returns Evidence items with a stable chunk key, so fusion can merge the same chunk
found by two paths and keep provenance (which path found it, at what rank).
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Optional

from app.stores.pg import PgStore

log = logging.getLogger(__name__)


@dataclass
class Evidence:
    chunk_id: Optional[int]
    text: str
    page: Optional[int]
    heading: Optional[str]
    doc_id: Optional[int]
    company: Optional[str] = None
    score: float = 0.0
    path: str = ""
    rank: int = 0
    meta: dict = field(default_factory=dict)

    def key(self) -> str:
        return f"c{self.chunk_id}" if self.chunk_id else f"t{hash(self.text) % 10**8}"

    def as_source(self, n: int) -> dict:
        return {"n": n, "doc_id": self.doc_id, "company": self.company, "page": self.page,
                "heading": self.heading, "path": self.path, "score": round(self.score, 4),
                "snippet": (self.text or "")[:420], "chunk_id": self.chunk_id}


# --------------------------------------------------------------------- dense
async def dense_search(pg: PgStore, embedding: list[float], scope: list[int] | None, k: int = 6) -> list[Evidence]:
    vec = PgStore.vec(embedding)
    rows = await pg.fetch(
        """SELECT c.chunk_id, c.text, c.page, c.heading, c.doc_id, d.company,
                  1 - (c.embedding <=> $1::vector) AS score
           FROM chunks c JOIN documents d USING (doc_id)
           WHERE c.level = 1 AND c.embedding IS NOT NULL
             AND ($3::int[] IS NULL OR c.doc_id = ANY($3::int[]))
           ORDER BY c.embedding <=> $1::vector
           LIMIT $2""", vec, k, scope)
    return [Evidence(r["chunk_id"], r["text"], r["page"], r["heading"], r["doc_id"], r["company"],
                     float(r["score"]), "dense", i + 1) for i, r in enumerate(rows)]


async def hyde_search(pg: PgStore, embedding: list[float], scope: list[int] | None, k: int = 4) -> list[Evidence]:
    vec = PgStore.vec(embedding)
    rows = await pg.fetch(
        """SELECT h.hq_id, h.question, h.chunk_id, c.text, c.page, c.heading, c.doc_id, d.company,
                  1 - (h.embedding <=> $1::vector) AS score
           FROM hypothetical_questions h
           JOIN chunks c ON c.chunk_id = h.chunk_id
           JOIN documents d ON d.doc_id = h.doc_id
           WHERE h.embedding IS NOT NULL AND ($3::int[] IS NULL OR h.doc_id = ANY($3::int[]))
           ORDER BY h.embedding <=> $1::vector
           LIMIT $2""", vec, k, scope)
    return [Evidence(r["chunk_id"], r["text"], r["page"], r["heading"], r["doc_id"], r["company"],
                     float(r["score"]), "hyde", i + 1, {"matched_question": r["question"]})
            for i, r in enumerate(rows)]


# --------------------------------------------------------------------- bm25
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


class BM25:
    """BM25 over the chunk corpus, with df/avgdl cached in Redis by corpus version."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    @staticmethod
    def build(docs: list[dict]) -> dict:
        df: dict[str, int] = {}
        lengths: list[int] = []
        for d in docs:
            toks = _tok(d["text"])
            lengths.append(len(toks))
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        n = len(docs) or 1
        avgdl = (sum(lengths) / n) if lengths else 1.0
        idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        return {"idf": idf, "avgdl": avgdl, "n": n}

    def score(self, query: str, doc_text: str, stats: dict) -> float:
        toks = _tok(query)
        if not toks:
            return 0.0
        dt = _tok(doc_text)
        if not dt:
            return 0.0
        tf: dict[str, int] = {}
        for t in dt:
            tf[t] = tf.get(t, 0) + 1
        dl = len(dt)
        avgdl = stats.get("avgdl") or 1.0
        total = 0.0
        for t in toks:
            if t not in tf:
                continue
            idf = stats["idf"].get(t, 0.0)
            f = tf[t]
            total += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
        return total


async def bm25_search(pg: PgStore, cache, query: str, scope: list[int] | None, k: int = 6) -> list[Evidence]:
    scope_key = ",".join(str(x) for x in sorted(scope or []))
    stats_key = f"nx:bm25:{scope_key or 'all'}"
    stats = await cache.get_json(stats_key) if cache else None
    corpus_version = await pg.fetchval("SELECT coalesce(max(chunk_id),0) FROM chunks WHERE level = 1")
    rows = await pg.fetch(
        """SELECT c.chunk_id, c.text, c.page, c.heading, c.doc_id, d.company
           FROM chunks c JOIN documents d USING (doc_id)
           WHERE c.level = 1 AND ($2::int[] IS NULL OR c.doc_id = ANY($2::int[]))""",
        None, scope)
    docs = [dict(r) for r in rows]
    if not stats or stats.get("version") != corpus_version:
        stats = BM25.build(docs)
        stats["version"] = corpus_version
        if cache:
            await cache.put_json(stats_key, stats, 3600)
    bm = BM25()
    scored = []
    for d in docs:
        s = bm.score(query, d["text"], stats)
        if s > 0:
            scored.append((s, d))
    scored.sort(key=lambda x: -x[0])
    return [Evidence(d["chunk_id"], d["text"], d["page"], d["heading"], d["doc_id"], d["company"],
                     s, "keyword", i + 1) for i, (s, d) in enumerate(scored[:k])]


# --------------------------------------------------------------------- sql
async def sql_search(pg: PgStore, plan, question: str, scope: list[int] | None, k: int = 20) -> list[Evidence]:
    """Structured lookup over financial_metrics. Templates only: no model-authored SQL."""
    where = ["1=1"]
    args: list = []
    if scope:
        args.append(scope)
        where.append(f"doc_id = ANY(${len(args)}::int[])")
    metrics = _metric_keys(plan.metrics)
    if metrics:
        args.append(metrics)
        where.append(f"metric = ANY(${len(args)}::text[])")
    if plan.companies:
        # the classifier returns the name as written in the question ("JPMorgan", "JPMorgan Chase"),
        # while the table stores the filing's own name; an equality test silently returned nothing
        args.append([c.lower() for c in plan.companies])
        where.append("EXISTS (SELECT 1 FROM unnest($%d::text[]) AS q(name) "
                     "WHERE lower(company) LIKE '%%' || q.name || '%%')" % len(args))
    if plan.years:
        args.append(plan.years)
        where.append(f"fiscal_year = ANY(${len(args)}::int[])")
    sql = f"""SELECT metric, label, value, unit, scale, period, company, fiscal_year, page, doc_id, snippet
              FROM financial_metrics WHERE {' AND '.join(where)}
              ORDER BY metric, fiscal_year DESC LIMIT {int(k)}"""
    rows = await pg.fetch(sql, *args)
    if not rows and metrics:
        rows = await pg.fetch(
            """SELECT metric, label, value, unit, scale, period, company, fiscal_year, page, doc_id, snippet
               FROM financial_metrics WHERE metric = ANY($1::text[])
               ORDER BY fiscal_year DESC LIMIT $2""", metrics, k)
    out = []
    for i, r in enumerate(rows):
        scaled = (float(r["value"]) * float(r["scale"] or 1)) if r["value"] is not None else None
        text = (f"{r['company']} {r['fiscal_year']} {r['metric']} ({r['label']}): "
                f"{_fmt_money(scaled)} [{r['unit']}, {r['period']}]")
        out.append(Evidence(None, text, r["page"], "financial_metrics", r["doc_id"], r["company"],
                            1.0 - i * 0.01, "sql", i + 1,
                            {"metric": r["metric"], "value": scaled, "label": r["label"],
                             "fiscal_year": r["fiscal_year"], "snippet": r["snippet"]}))
    return out


def _metric_keys(names: list[str]) -> list[str]:
    """Map a question's wording ("net revenue", "total revenues") onto stored metric keys."""
    from app.ingest.metrics import METRIC_MAP, _normalise_metric
    keys: list[str] = []
    for name in names or []:
        key = _normalise_metric(str(name)) or str(name).strip().lower()
        if key not in keys:
            keys.append(key)
    return keys


def _fmt_money(v: Optional[float]) -> str:
    if v is None:
        return "n/a"
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"${v / 1e6:,.1f}M"
    if a >= 1e3:
        return f"${v / 1e3:,.0f}K"
    return f"${v:,.2f}"


# --------------------------------------------------------------------- graph
async def graph_search(pg: PgStore, graph, plan, question: str, scope: list[int] | None, k: int = 6) -> list[Evidence]:
    entities = plan.entities or [c for c in plan.companies] or []
    if not entities:
        # fall back to capitalised phrases in the question
        entities = [w for w in re.findall(r"\b[A-Z][A-Za-z&.\-]{2,}\b", question)][:4]
    if not entities:
        return []
    # an empty scope list means "no document filter"; passing [] through made the Cypher
    # `doc_id IN $scope` test fail for every row, so the graph path always came back empty
    rows = await graph.sections_mentioning(entities, scope or None, limit=k)
    if not rows:
        return []
    ids = [r["section_id"] for r in rows]
    sec_rows = await pg.fetch(
        """SELECT c.chunk_id, c.section_id, c.text, c.page, c.heading, c.doc_id, d.company
           FROM chunks c JOIN documents d USING (doc_id)
           WHERE c.section_id = ANY($1::int[])
           ORDER BY c.level DESC, c.chunk_id""", ids)
    by_section: dict[int, dict] = {}
    for r in sec_rows:
        by_section.setdefault(r["section_id"], dict(r))
    out = []
    for i, r in enumerate(rows):
        c = by_section.get(r["section_id"])
        if not c:
            continue
        out.append(Evidence(c["chunk_id"], c["text"], c["page"], c["heading"], c["doc_id"], c["company"],
                            1.0 - i * 0.05, "graph", i + 1,
                            {"entity": r["entity"], "mentions": r["mentions"],
                             "section_id": r["section_id"]}))
    return out[:k]


# --------------------------------------------------------------------- fusion
def rrf(rankings: dict[str, list[Evidence]], k: int = 60, weights: dict[str, float] | None = None) -> list[Evidence]:
    weights = weights or {}
    fused: dict[str, Evidence] = {}
    scores: dict[str, float] = {}
    for path, items in rankings.items():
        w = weights.get(path, 1.0)
        for rank, ev in enumerate(items, start=1):
            key = ev.key()
            scores[key] = scores.get(key, 0.0) + w * (1.0 / (k + rank))
            if key in fused:
                prev = fused[key]
                if path not in prev.meta.get("paths", []):
                    prev.meta.setdefault("paths", [prev.path]).append(path)
            else:
                ev.meta.setdefault("paths", [path])
                fused[key] = ev
    ordered = sorted(fused.values(), key=lambda e: -scores[e.key()])
    for ev in ordered:
        ev.score = scores[ev.key()]
    return ordered
