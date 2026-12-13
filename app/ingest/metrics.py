"""Financial metric extraction: table/regex pass first, LLM pass only for what the tables miss.

Everything lands in the financial_metrics table with a normalised metric key, the label as
printed, a scale multiplier and the page it came from, so SQL answers can cite a page.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

log = logging.getLogger(__name__)

METRIC_MAP = {
    "total revenue": "revenue", "total revenues": "revenue", "net revenue": "revenue",
    "total net revenue": "revenue", "total net revenues": "revenue",
    "revenues": "revenue", "revenue": "revenue", "net sales": "revenue", "total net sales": "revenue",
    "net income": "net_income", "net earnings": "net_income", "net loss": "net_income",
    "operating income": "operating_income", "income from operations": "operating_income",
    "gross profit": "gross_profit", "gross margin": "gross_margin",
    "diluted earnings per share": "eps_diluted", "basic earnings per share": "eps_basic",
    "earnings per share": "eps_diluted", "diluted eps": "eps_diluted",
    "total assets": "total_assets", "total liabilities": "total_liabilities",
    "cash and cash equivalents": "cash", "total equity": "equity",
    "operating cash flow": "operating_cash_flow", "free cash flow": "free_cash_flow",
    "research and development": "rnd_expense", "operating expenses": "operating_expenses",
    "return on equity": "roe", "return on tangible common equity": "rotce",
}

SCALE_WORDS = {"thousand": 1_000, "thousands": 1_000, "million": 1_000_000, "millions": 1_000_000,
               "billion": 1_000_000_000, "billions": 1_000_000_000}

NUM_RE = re.compile(r"\(?-?\$?\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?")
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def _num(raw: str) -> Optional[float]:
    s = raw.strip().replace("$", "").replace(",", "").replace(" ", "")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def _normalise_metric(label: str) -> Optional[str]:
    key = re.sub(r"[^a-z ]", " ", label.lower())
    key = re.sub(r"\s+", " ", key).strip()
    # per-share lines read "Net earnings (loss) per average equivalent Class A share"; without
    # this guard the "net earnings" substring claims them and records EPS as net income.
    if ("per share" in key or "per average equivalent" in key) and "earnings" in key:
        return "eps_diluted"
    if key in METRIC_MAP:
        return METRIC_MAP[key]
    for k, v in METRIC_MAP.items():
        if key.startswith(k) or k in key:
            return v
    return None


CHANGE_PREFIXES = ("increase", "decrease", "net change", "change in", "beginning", "ending",
                   "cash paid", "cash received", "net cash")
# a label that describes a movement is not the balance itself
CHANGE_LABEL_WORDS = ("beginning of", "end of the year", "change during", "net change")


def _label_quality(label: str) -> int:
    """3 = exact metric label, 2 = a total line, 1 = prefix match, 0 = loose substring.

    Without this, "Sales and service revenues" (a component) was stored as revenue ahead of
    "Total revenues" simply because it appears first in the statement.
    """
    key = re.sub(r"[^a-z ]", " ", (label or "").lower())
    key = re.sub(r"\s+", " ", key).strip()
    if key.startswith("total ") and key[6:] in METRIC_MAP:
        return 4  # "Total net revenue" is the headline figure, not a component line
    if key in METRIC_MAP:
        return 3
    if key.startswith("total "):
        return 2
    if any(key.startswith(k) for k in METRIC_MAP):
        return 1
    return 0


def _detect_scale(text: str, company: str) -> int:
    low = text.lower()
    for word, mult in SCALE_WORDS.items():
        if f"in {word}" in low or f"({word})" in low:
            return mult
    if "in millions" in low or "usd millions" in low:
        return 1_000_000
    if "in billions" in low:
        return 1_000_000_000
    return 1


FINANCIAL_HEADINGS = ("consolidated statements", "financial statements", "selected financial",
                      "results of operations", "management discussion", "md&a", "income statement",
                      "balance sheet", "financial highlights", "five-year", "summary of")


STATEMENT_MARKERS = ("total revenues", "total revenue", "net earnings", "net income",
                     "total assets", "shareholders' equity", "consolidated statements")

# A filing PDF often renders a table as one token per line: the label, then "$", then the figure.
# Those rows were invisible to the line-based passes, which is why the table came back empty.
SKIP_TOKEN = re.compile(r"^[\$\u2014\u2013\-\*%\(\)\s]+$")
YEAR_TOKEN = re.compile(r"^(19|20)\d{2}$")


def _is_financial_section(heading: str, text: str = "") -> bool:
    h = (heading or "").lower()
    if any(k in h for k in FINANCIAL_HEADINGS):
        return True
    low = (text or "")[:4000].lower()
    # Two distinct statement markers, not one: a single stray "total assets" in a footnote was
    # enough to mine numbers out of it, which produced plausible-looking but wrong figures.
    hits = sum(1 for k in STATEMENT_MARKERS if k in low)
    return hits >= 2 and bool(re.search(r"\d{1,3},\d{3}", low))


def extract_from_sections(sections: list[dict], company: str, fiscal_year: Optional[int]) -> list[dict]:
    """Table + sentence pass, restricted to sections that are actually financial statements.

    A number scraped from an unrelated table is worse than no number, so unless a section
    heading looks like financial statements, we do not mine it.
    """
    out: list[dict] = []
    def _rank(sec: dict) -> tuple[int, int]:
        h = (sec.get("heading") or "").lower()
        return (0 if any(k in h for k in FINANCIAL_HEADINGS) else 1, sec.get("page_start") or 0)
    for sec in sorted(sections, key=_rank):
        text = sec.get("text") or ""
        if not text:
            continue
        if not _is_financial_section(sec.get("heading") or "", text):
            continue
        scale = _detect_scale(text, company)
        # 1) markdown table rows: | label | value | value |
        for line in text.splitlines():
            if not line.strip().startswith("|") or line.count("|") < 3:
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not cells:
                continue
            label = cells[0]
            metric = _normalise_metric(label)
            if not metric:
                continue
            nums = [(_num(c), c) for c in cells[1:] if NUM_RE.fullmatch(c.strip() or "")]
            nums = [(v, c) for v, c in nums if v is not None]
            if not nums:
                continue
            value, raw = nums[0]
            out.append({"metric": metric, "label": label[:120], "value": value, "unit": "USD",
                        "scale": scale, "page": sec.get("page_start"), "method": "table",
                        "section_id": sec.get("section_id"), "snippet": line[:240]})
        # 2) plain-text table rows: "Total revenues      129,500   118,000"
        for line in text.splitlines():
            if line.strip().startswith("|") or len(line) > 200:
                continue
            cells = [c.strip() for c in re.split(r"\s{2,}", line.strip()) if c.strip()]
            if len(cells) < 2:
                continue
            metric = _normalise_metric(cells[0])
            if not metric:
                continue
            nums = []
            for c in cells[1:]:
                v = _num(c) if NUM_RE.fullmatch(c.replace(" ", "")) else None
                if v is not None:
                    nums.append(v)
            if not nums:
                continue
            out.append({"metric": metric, "label": cells[0][:120], "value": nums[0], "unit": "USD",
                        "scale": scale, "page": sec.get("page_start"), "method": "table-text",
                        "section_id": sec.get("section_id"), "snippet": line[:240]})

        # 3) stacked cells: label on one line, "$" alone, then the figure (common PDF table layout)
        lines = [ln.strip() for ln in text.splitlines()]
        for idx, line in enumerate(lines):
            if not line or len(line) > 120 or line.endswith(".") or len(line.split()) > 14:
                continue
            if NUM_RE.fullmatch(line.replace(" ", "")):
                continue
            if line.lower().startswith(CHANGE_PREFIXES):
                continue
            if any(w in line.lower() for w in CHANGE_LABEL_WORDS):
                continue
            metric = _normalise_metric(line)
            if not metric:
                continue
            values: list[tuple[float, str]] = []
            year: Optional[int] = None
            for nxt in lines[idx + 1:idx + 10]:
                token = nxt.strip()
                if not token or SKIP_TOKEN.match(token):
                    continue
                if YEAR_TOKEN.match(token):
                    year = year or int(token)
                    continue
                if NUM_RE.fullmatch(token.replace(" ", "")):
                    val = _num(token)
                    if val is not None:
                        values.append((val, token))
                else:
                    break
                if len(values) >= 3:
                    break
            if not values:
                continue
            out.append({"metric": metric, "label": line[:120], "value": values[0][0], "unit": "USD",
                        "scale": scale, "page": sec.get("page_start"), "method": "stacked",
                        "section_id": sec.get("section_id"),
                        "snippet": (line + " " + " ".join(v[1] for v in values))[:240],
                        "row_year": year})
        # 4) prose pass: "$1.2 billion" style
        for m in re.finditer(r"(?P<label>[A-Z][A-Za-z ]{2,40}?)\s+(?:of|was|were|totaled|reached|grew to)\s+\$?(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>billion|million|thousand)?", text):
            label = m.group("label").strip()
            metric = _normalise_metric(label)
            if not metric:
                continue
            value = _num(m.group("num"))
            if value is None:
                continue
            mult = SCALE_WORDS.get((m.group("unit") or "").lower(), scale)
            out.append({"metric": metric, "label": label[:120], "value": value, "unit": "USD",
                        "scale": mult, "page": sec.get("page_start"), "method": "regex",
                        "section_id": sec.get("section_id"), "snippet": m.group(0)[:240]})
    # keep the first (usually the most prominent) row per metric
    seen: dict[str, dict] = {}
    for row in out:
        current = seen.get(row["metric"])
        if current is None or _label_quality(row["label"]) > _label_quality(current["label"]):
            seen[row["metric"]] = row
    rows = list(seen.values())
    for r in rows:
        if r["metric"] in ("roe", "rotce", "gross_margin"):
            r["scale"] = 1
            r["unit"] = "%"
        if r["metric"] in ("eps_diluted", "eps_basic"):
            # per-share figures are already dollars: applying the statement's "in millions"
            # scale turned $66,412 per A share into $66bn
            r["scale"] = 1
            r["unit"] = "USD/share"
        r["company"] = company
        r["fiscal_year"] = r.pop("row_year", None) or fiscal_year
        r["period"] = "FY"
    return rows


LLM_METRIC_PROMPT = """You extract financial metrics from a filing excerpt.
Return ONLY a JSON array. Each item: {{"metric": one of {keys}, "label": "<as printed>",
"value": <number as printed, no currency symbol>, "scale": 1|1000|1000000|1000000000,
"unit": "USD", "page": <page or null>, "quote": "<max 15 words from the text>"}}.
Use null for values you cannot find. Do not invent numbers. Excerpt:
---
{excerpt}
---"""


async def extract_with_llm(llm, sections: list[dict], company: str, fiscal_year: Optional[int],
                           max_sections: int = 3) -> list[dict]:
    """Second pass over the most numeric sections, for metrics the tables didn't expose."""
    if llm is None or not llm.enabled:
        return []
    candidates = sorted(sections, key=lambda s: -(len(re.findall(r"\d{1,3}(?:,\d{3})+", s.get("text") or ""))))
    rows: list[dict] = []
    for sec in candidates[:max_sections]:
        excerpt = (sec.get("text") or "")[:6000]
        if len(re.findall(r"\d", excerpt)) < 20:
            continue
        prompt = LLM_METRIC_PROMPT.format(keys=sorted(set(METRIC_MAP.values())), excerpt=excerpt)
        try:
            data = await llm.json_call(prompt, max_tokens=900)
        except Exception as exc:  # noqa: BLE001
            log.warning("llm metric extraction failed: %s", exc)
            continue
        if isinstance(data, dict):
            data = data.get("metrics") or []
        for item in data if isinstance(data, list) else []:
            try:
                metric = item.get("metric")
                if metric not in set(METRIC_MAP.values()):
                    continue
                value = float(item.get("value"))
            except (TypeError, ValueError):
                continue
            rows.append({"metric": metric, "label": (item.get("label") or metric)[:120], "value": value,
                         "unit": "USD", "scale": int(item.get("scale") or 1),
                         "page": item.get("page") or sec.get("page_start"), "method": "llm",
                         "section_id": sec.get("section_id"), "snippet": (item.get("quote") or "")[:240],
                         "company": company, "fiscal_year": fiscal_year, "period": "FY"})
    return rows


def merge_rows(rule_rows: list[dict], llm_rows: list[dict]) -> list[dict]:
    """Rules win on conflict (they read the table directly); the LLM only fills gaps."""
    by_metric = {r["metric"]: r for r in rule_rows}
    for r in llm_rows:
        by_metric.setdefault(r["metric"], r)
    return list(by_metric.values())
