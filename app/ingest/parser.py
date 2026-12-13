"""Two-pass, layout-aware PDF parsing.

Pass 1 (structure): pymupdf4llm renders each page to markdown, which keeps headings,
bullets and reading order far better than raw text extraction.
Pass 2 (tables): pdfplumber pulls real tables with cell boundaries; each table becomes its
own section so numeric extraction never has to guess where a column starts.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)

HEADING_PATTERNS = [
    re.compile(r"^#{1,4}\s+(.{3,120})$"),
    re.compile(r"^(item\s+\d+[a-z]?\.?\s+.{2,90})$", re.I),
    re.compile(r"^(part\s+[ivx]+\.?\s+.{2,90})$", re.I),
    re.compile(r"^(note\s+\d+\.?\s+.{2,90})$", re.I),
]


@dataclass
class ParsedSection:
    heading: str
    heading_level: int
    seq: int
    content_type: str
    page_start: int
    page_end: int
    text: str


@dataclass
class ParsedDoc:
    page_count: int
    sections: list[ParsedSection] = field(default_factory=list)
    markdown: str = ""
    tables: list[dict] = field(default_factory=list)


def _clean(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _table_to_markdown(rows: list[list[Optional[str]]]) -> str:
    rows = [[(c or "").strip() for c in r] for r in rows if r and any((c or "").strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] * width) + "|"]
    for r in rows[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def extract_tables(path: str, max_pages: int = 140) -> list[dict]:
    """Pass 2. pdfplumber is slow, so it only runs on pages that look tabular."""
    try:
        import pdfplumber
    except Exception as exc:  # noqa: BLE001
        log.warning("pdfplumber unavailable: %s", exc)
        return []
    tables: list[dict] = []
    try:
        with pdfplumber.open(path) as pdf:
            for pno, page in enumerate(pdf.pages[:max_pages], start=1):
                txt = page.extract_text() or ""
                if txt.count("$") < 2 and not re.search(r"\b\d{1,3}(,\d{3})+\b", txt):
                    continue
                for t in page.extract_tables():
                    md = _table_to_markdown(t)
                    if md and len(md) > 40:
                        tables.append({"page": pno, "markdown": md, "rows": len(t)})
    except Exception as exc:  # noqa: BLE001
        log.warning("table extraction failed: %s", exc)
    return tables


def _heading_of(line: str) -> Optional[tuple[str, int]]:
    stripped = line.strip()
    if not stripped or len(stripped) > 140:
        return None
    for i, pat in enumerate(HEADING_PATTERNS):
        m = pat.match(stripped)
        if m:
            return _clean(m.group(1))[:120], (1 if i == 0 else 2)
    # ALL CAPS short lines are headings in filings
    if 3 <= len(stripped) <= 70 and stripped.upper() == stripped and re.search(r"[A-Z]{3}", stripped):
        return stripped.title()[:120], 3
    return None


def parse_pdf(path: str, company: str = "", max_pages: int = 400) -> ParsedDoc:
    import pymupdf  # PyMuPDF

    doc = pymupdf.open(path)
    page_count = min(doc.page_count, max_pages)
    markdown_pages: list[tuple[int, str]] = []
    for i in range(page_count):
        page = doc[i]
        try:
            import pymupdf4llm
            md = pymupdf4llm.to_markdown(doc, pages=[i], show_progress=False)
        except Exception:  # noqa: BLE001 - fall back to plain text layout
            md = page.get_text("text")
        markdown_pages.append((i + 1, md))
    doc.close()

    sections: list[ParsedSection] = []
    current = ParsedSection(heading="Cover", heading_level=1, seq=0, content_type="text",
                            page_start=1, page_end=1, text="")
    buffer: list[str] = []

    def flush() -> None:
        nonlocal current, buffer
        body = _clean("\n".join(buffer))
        if body:
            current.text = body
            current.page_end = max(current.page_end, current.page_start)
            sections.append(current)
        buffer = []

    for pno, md in markdown_pages:
        for raw_line in md.splitlines():
            head = _heading_of(raw_line)
            if head:
                flush()
                current = ParsedSection(heading=head[0], heading_level=head[1], seq=len(sections),
                                        content_type="text", page_start=pno, page_end=pno, text="")
                continue
            buffer.append(raw_line)
            current.page_end = pno
    flush()

    # merge pass-2 tables into their own sections, anchored at their page
    for t in extract_tables(path):
        sections.append(ParsedSection(heading=f"Table (page {t['page']})", heading_level=2,
                                      seq=len(sections), content_type="table",
                                      page_start=t["page"], page_end=t["page"], text=t["markdown"]))

    if not sections:
        sections = [ParsedSection(heading="Document", heading_level=1, seq=0, content_type="text",
                                  page_start=1, page_end=page_count,
                                  text=_clean("\n".join(m for _, m in markdown_pages)))]

    sections.sort(key=lambda s: (s.page_start, 0 if s.content_type == "table" else 1))
    for i, s in enumerate(sections):
        s.seq = i
    return ParsedDoc(page_count=page_count, sections=sections,
                     markdown="\n\n".join(m for _, m in markdown_pages))
