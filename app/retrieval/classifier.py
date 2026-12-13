"""QueryPlan classifier: decides which retrieval paths a question needs.

Categories follow the project spec: factual, comparative, relational, multi-hop, metric,
out-of-scope. The LLM is asked for a strict JSON plan; a deterministic rule set answers the
same question when the LLM is unavailable, and every plan is cached in Redis L3 so the same
question never pays for classification twice.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

log = logging.getLogger(__name__)

CATEGORIES = ["factual", "comparative", "relational", "multi-hop", "metric", "out-of-scope"]

PLAN_PROMPT = """You route questions over a corpus of financial filings (10-K / annual report).
Choose the retrieval paths that will answer the question. Paths:
- dense: semantic similarity over chunk embeddings (definitions, narrative, explanations)
- keyword: BM25 exact-term match (tickers, product codes, standard names, quoted strings)
- graph: Neo4j relationships between companies, people, products, risk factors (who competes with whom, what a company acquired, entities co-mentioned)
- sql: the structured financial_metrics table (revenue, net income, EPS, assets ... by company and year)

Return JSON exactly like:
{{"category": "factual|comparative|relational|multi-hop|metric|out-of-scope",
 "paths": ["dense", "keyword", "graph", "sql"],
 "entities": ["company or entity names in the question"],
 "metrics": ["revenue", "net_income", ...],
 "years": [2023],
 "companies": ["JPMorgan"],
 "comparative": false,
 "needs_calculator": false,
 "rationale": "one short sentence"}}

Rules:
- numeric/financial-value questions -> include "sql"
- relationship or "who/what is connected/competes/acquired" -> include "graph"
- questions spanning several documents or several hops -> "multi-hop" with dense+graph+sql
- small talk, general knowledge, or anything not about these documents -> "out-of-scope", paths []
Question: {question}
Documents available: {doc_list}"""


@dataclass
class QueryPlan:
    category: str = "factual"
    paths: list[str] = field(default_factory=lambda: ["dense", "keyword"])
    entities: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    comparative: bool = False
    needs_calculator: bool = False
    rationale: str = ""
    source: str = "rules"      # rules | llm | cache

    def to_dict(self) -> dict:
        return asdict(self)


METRIC_HINTS = {
    "revenue": ["revenue", "revenues", "sales", "top line"],
    "net_income": ["net income", "net earnings", "profit", "bottom line", "net loss"],
    "eps_diluted": ["eps", "earnings per share", "diluted"],
    "operating_income": ["operating income", "income from operations"],
    "total_assets": ["total assets", "assets"],
    "cash": ["cash", "liquidity", "cash and equivalents"],
    "equity": ["equity", "book value"],
    "gross_margin": ["gross margin"],
    "roe": ["return on equity", "roe"],
    "rotce": ["return on tangible common equity", "rotce"],
}
RELATIONAL = re.compile(r"\b(who|whom|compete|competitor|acquire|acquisition|subsidiar|partner|supplier|customer|related|connect|relationship|own|board|ceo|cfo)\b", re.I)
COMPARATIVE = re.compile(r"\b(compare|versus|vs\.?|higher|lower|more than|less than|increase|decrease|growth|change|difference|year over year|yoy)\b", re.I)
MULTIHOP = re.compile(r"\b(and also|both|across|which companies|all companies|list every|why did .* after)\b", re.I)
OFFTOPIC = re.compile(r"^(hi|hello|hey|thanks|thank you|who are you|what can you do)\b", re.I)


def rule_plan(question: str, docs: list[dict] | None = None) -> QueryPlan:
    q = question.lower()
    paths: list[str] = []
    metrics = [m for m, hints in METRIC_HINTS.items() if any(h in q for h in hints)]
    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", q)]
    companies = []
    for d in docs or []:
        name = (d.get("company") or "").strip()
        if name and name.lower().split()[0] in q:
            companies.append(name)

    if OFFTOPIC.match(q.strip()):
        return QueryPlan(category="out-of-scope", paths=[], rationale="small talk", source="rules")

    if metrics and re.search(r"\b(what was|how much|value|amount|total|grew|grow|increase|decrease|change|compare)\b", q):
        paths.append("sql")
    if RELATIONAL.search(q):
        paths.append("graph")
    if re.search(r'"[^"]+"|\b[A-Z]{2,6}\b|\b\d{3,}\b', question):
        paths.append("keyword")
    if not paths or re.search(r"\b(explain|why|how|describe|summar|risk|strategy|outlook)\b", q):
        paths.append("dense")
    if metrics and "sql" not in paths:
        paths.append("sql")
    if COMPARATIVE.search(q) and "sql" not in paths:
        paths.append("sql")
    paths = list(dict.fromkeys(paths))

    category = "factual"
    if metrics:
        category = "metric"
    if COMPARATIVE.search(q):
        category = "comparative"
    if RELATIONAL.search(q):
        category = "relational"
    if MULTIHOP.search(q) or len(paths) >= 3:
        category = "multi-hop"
    return QueryPlan(category=category, paths=paths, metrics=metrics, years=years,
                     companies=companies, comparative=bool(COMPARATIVE.search(q)),
                     needs_calculator=bool(re.search(r"\b(percent|%|ratio|margin|growth|difference|times)\b", q)),
                     rationale="deterministic rules", source="rules")


async def classify(question: str, docs: list[dict], llm, cache=None) -> QueryPlan:
    if cache is not None:
        cached = await cache.get_plan(question)
        if cached:
            plan = QueryPlan(**{k: v for k, v in cached.items() if k in QueryPlan.__dataclass_fields__})
            plan.source = "cache"
            return plan

    plan: QueryPlan | None = None
    if llm is not None and llm.enabled:
        doc_list = ", ".join(f"{d.get('company')} {d.get('fiscal_year') or ''}".strip() for d in docs[:8]) or "none"
        try:
            data = await llm.json_call(PLAN_PROMPT.format(question=question, doc_list=doc_list),
                                       max_tokens=400, fast=True)
            if isinstance(data, dict):
                plan = QueryPlan(
                    category=str(data.get("category") or "factual"),
                    paths=[p for p in (data.get("paths") or []) if p in {"dense", "keyword", "graph", "sql"}],
                    entities=[str(e) for e in (data.get("entities") or [])][:6],
                    metrics=[str(m) for m in (data.get("metrics") or [])][:4],
                    years=[int(y) for y in (data.get("years") or []) if str(y).isdigit()][:4],
                    companies=[str(c) for c in (data.get("companies") or [])][:4],
                    comparative=bool(data.get("comparative")),
                    needs_calculator=bool(data.get("needs_calculator")),
                    rationale=str(data.get("rationale") or "")[:200],
                    source="llm",
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("llm classifier failed, using rules: %s", exc)

    if plan is None or (plan.category != "out-of-scope" and not plan.paths):
        plan = rule_plan(question, docs)

    if plan.category != "out-of-scope" and not plan.paths:
        plan.paths = ["dense", "keyword"]
    if cache is not None and plan.source == "llm":
        await cache.put_plan(question, plan.to_dict())
    return plan
