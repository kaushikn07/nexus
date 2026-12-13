"""Tool definitions in MCP-compatible JSON Schema form.

The same registry drives the ReAct loop and is served at /api/mcp/tools, so an MCP client
sees exactly the tools the agent can call.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

TOOL_SPECS: list[dict] = [
    {
        "name": "SemanticSearch",
        "description": "Dense vector search over filing chunks (pgvector cosine). Use for definitions, "
                       "narrative explanations, risk language and anything paraphrased.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "natural-language query"},
            "top_k": {"type": "integer", "default": 6}}, "required": ["query"]},
    },
    {
        "name": "KeywordSearch",
        "description": "BM25 keyword search over the same chunks. Use for exact terms, tickers, "
                       "product names, quoted phrases and codes.",
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string"}, "top_k": {"type": "integer", "default": 6}},
            "required": ["query"]},
    },
    {
        "name": "GraphSearch",
        "description": "Neo4j traversal over Company/Filing/Section/Entity relationships. Use for "
                       "relational or multi-hop questions: who competes with whom, what was acquired, "
                       "which sections mention an entity.",
        "inputSchema": {"type": "object", "properties": {
            "entity": {"type": "string"}, "hops": {"type": "integer", "default": 1}},
            "required": ["entity"]},
    },
    {
        "name": "SQLQuery",
        "description": "Structured lookup over the financial_metrics table (revenue, net income, EPS, "
                       "assets ...). Use for numeric or comparative questions. Filters only; the SQL is "
                       "templated server-side, never model-authored.",
        "inputSchema": {"type": "object", "properties": {
            "metric": {"type": "string"}, "company": {"type": "string"},
            "year": {"type": "integer"}}, "required": ["metric"]},
    },
    {
        "name": "Calculator",
        "description": "Evaluate an arithmetic expression over numbers already retrieved (growth rates, "
                       "margins, differences). Never used to fetch new numbers.",
        "inputSchema": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. (129500-118000)/118000*100"}},
            "required": ["expression"]},
    },
]

TOOL_NAMES = [t["name"] for t in TOOL_SPECS]


def manifest() -> dict:
    return {"protocol": "mcp", "version": "2025-06-18", "tools": TOOL_SPECS}


async def calculator(expression: str) -> dict:
    """Arithmetic only: no names, no calls, no attribute access."""
    import ast
    import operator

    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
           ast.Mod: operator.mod}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")

    try:
        value = ev(ast.parse(expression, mode="eval"))
        return {"expression": expression, "value": round(float(value), 4)}
    except Exception as exc:  # noqa: BLE001
        return {"expression": expression, "error": str(exc)}
