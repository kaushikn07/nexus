"""Neo4j graph layer.

Model
  (:Company)-[:FILED]->(:Filing)-[:HAS_SECTION]->(:Section)
  (:Section)-[:MENTIONS]->(:Entity)
  (:Filing)-[:REPORTS {period}]->(:Metric)
  (:Company)-[:MENTIONS]->(:Entity)          # rolled up, powers 2-hop questions

Retrieval never returns answer text from the graph: it returns section ids, which are
resolved back to Postgres chunks. The graph is an index over relationships, not a copy
of the document.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from neo4j import AsyncGraphDatabase

log = logging.getLogger(__name__)

CONSTRAINTS = [
    "CREATE CONSTRAINT company_name IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT filing_id IF NOT EXISTS FOR (f:Filing) REQUIRE f.doc_id IS UNIQUE",
    "CREATE CONSTRAINT section_id IF NOT EXISTS FOR (s:Section) REQUIRE s.section_id IS UNIQUE",
    "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
    "CREATE INDEX metric_name IF NOT EXISTS FOR (m:Metric) ON (m.name)",
]


class GraphStore:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self.uri, self.user, self.password, self.database = uri, user, password, database
        self.driver: Optional[Any] = None
        self.enabled = False
        self.last_error: Optional[str] = None

    async def connect(self) -> None:
        if not (self.uri and self.password):
            return
        try:
            self.driver = AsyncGraphDatabase.driver(self.uri, auth=(self.user, self.password),
                                                    connection_timeout=15, max_connection_lifetime=300)
            await self.driver.verify_connectivity()
            self.enabled = True
            async with self.driver.session(database=self.database) as s:
                for stmt in CONSTRAINTS:
                    await s.run(stmt)
            log.info("neo4j ready")
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.enabled = False
            log.warning("neo4j unavailable: %s", exc)

    async def close(self) -> None:
        if self.driver:
            await self.driver.close()

    async def _run(self, cypher: str, **params: Any) -> list[dict]:
        if not self.enabled:
            return []
        async with self.driver.session(database=self.database) as s:
            res = await s.run(cypher, **params)
            return [dict(r) async for r in res]

    # ---------------- writes ----------------
    async def write_filing(self, doc: dict, sections: list[dict], metrics: list[dict], entities: list[dict]) -> dict:
        if not self.enabled:
            return {"nodes": 0, "rels": 0}
        q = """
        MERGE (c:Company {name: $company})
        MERGE (f:Filing {doc_id: $doc_id})
          SET f.year = $year, f.doc_type = $doc_type, f.filename = $filename, f.pages = $pages
        MERGE (c)-[:FILED]->(f)
        WITH c, f
        UNWIND $sections AS sec
        MERGE (s:Section {section_id: sec.section_id})
          SET s.heading = sec.heading, s.page = sec.page, s.seq = sec.seq, s.kind = sec.kind
        MERGE (f)-[:HAS_SECTION]->(s)
        WITH DISTINCT c, f
        UNWIND $metrics AS m
        MERGE (mt:Metric {name: m.metric, filing: $doc_id})
          SET mt.value = m.value, mt.unit = m.unit, mt.period = m.period, mt.page = m.page
        MERGE (f)-[:REPORTS]->(mt)
        RETURN count(DISTINCT mt) AS metrics
        """
        await self._run(q, company=doc["company"], doc_id=doc["doc_id"], year=doc.get("fiscal_year"),
                        doc_type=doc.get("doc_type"), filename=doc.get("filename"), pages=doc.get("page_count"),
                        sections=[{"section_id": s["section_id"], "heading": s.get("heading"),
                                   "page": s.get("page_start"), "seq": s.get("seq"),
                                   "kind": s.get("content_type")} for s in sections],
                        metrics=metrics)
        if entities:
            q2 = """
            MATCH (f:Filing {doc_id: $doc_id})
            UNWIND $entities AS e
            MERGE (en:Entity {name: e.name})
              SET en.type = coalesce(e.type, 'ENTITY')
            MERGE (f)-[m:MENTIONS]->(en)
              ON CREATE SET m.count = e.count
              ON MATCH SET m.count = m.count + e.count
            WITH DISTINCT en
            MATCH (c:Company)-[:FILED]->(:Filing {doc_id: $doc_id})
            MERGE (c)-[:MENTIONS]->(en)
            RETURN count(*) AS x
            """
            await self._run(q2, doc_id=doc["doc_id"], entities=entities)
            q3 = """
            MATCH (f:Filing {doc_id: $doc_id})-[:HAS_SECTION]->(s:Section)
            UNWIND $links AS l
            MATCH (en:Entity {name: l.entity})
            MERGE (s)-[r:MENTIONS]->(en)
              ON CREATE SET r.count = l.count
            RETURN count(r) AS rels
            """
            await self._run(q3, doc_id=doc["doc_id"], links=entities)
        counts = await self.counts()
        return counts

    async def delete_filing(self, doc_id: int) -> None:
        await self._run("MATCH (f:Filing {doc_id: $doc_id}) DETACH DELETE f", doc_id=doc_id)

    # ---------------- reads ----------------
    async def counts(self) -> dict:
        rows = await self._run(
            "MATCH (n) WITH labels(n)[0] AS label, count(*) AS c "
            "RETURN collect({label: label, count: c}) AS labels")
        rels = await self._run("MATCH ()-[r]->() RETURN count(r) AS rels")
        labels = {r["label"]: r["count"] for r in (rows[0]["labels"] if rows else [])}
        return {"nodes": sum(labels.values()), "labels": labels,
                "relationships": rels[0]["rels"] if rels else 0}

    async def sections_mentioning(self, entities: list[str], scope: list[int] | None = None,
                                  limit: int = 6) -> list[dict]:
        """Two-hop: entity -> section -> filing, restricted to the document scope."""
        if not self.enabled or not entities:
            return []
        q = """
        UNWIND $entities AS name
        MATCH (en:Entity)
        WITH name, en, [t IN split(toLower(name), ' ') WHERE size(t) > 2] AS tokens
        WHERE toLower(en.name) CONTAINS toLower(name)
           OR any(t IN tokens WHERE toLower(en.name) CONTAINS t)
        MATCH (s:Section)-[m:MENTIONS]->(en)
        MATCH (f:Filing)-[:HAS_SECTION]->(s)
        WHERE $scope IS NULL OR f.doc_id IN $scope
        RETURN s.section_id AS section_id, s.heading AS heading, s.page AS page,
               f.doc_id AS doc_id, en.name AS entity, m.count AS mentions
        ORDER BY mentions DESC
        LIMIT $limit
        """
        return await self._run(q, entities=entities, scope=scope, limit=limit)

    async def entity_neighbours(self, entity: str, limit: int = 12) -> list[dict]:
        q = """
        MATCH (en:Entity)
        WHERE toLower(en.name) CONTAINS toLower($entity)
        MATCH (c:Company)-[:MENTIONS]->(en)
        OPTIONAL MATCH (c)-[:MENTIONS]->(other:Entity)
        WHERE other <> en
        RETURN c.name AS company, collect(DISTINCT other.name)[0..$limit] AS co_mentioned
        LIMIT 5
        """
        return await self._run(q, entity=entity, limit=limit)

    async def filings_for_company(self, company: str) -> list[dict]:
        q = """
        MATCH (c:Company)-[:FILED]->(f:Filing)
        WHERE toLower(c.name) CONTAINS toLower($company)
        RETURN c.name AS company, f.doc_id AS doc_id, f.year AS year, f.filename AS filename
        ORDER BY f.year DESC
        """
        return await self._run(q, company=company)

    async def metrics_for_company(self, company: str) -> list[dict]:
        q = """
        MATCH (c:Company)-[:FILED]->(f:Filing)-[:REPORTS]->(m:Metric)
        WHERE toLower(c.name) CONTAINS toLower($company)
        RETURN m.name AS metric, m.value AS value, m.unit AS unit, m.period AS period,
               f.doc_id AS doc_id, f.year AS year
        ORDER BY m.name
        """
        return await self._run(q, company=company)
