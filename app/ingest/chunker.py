"""Hierarchical chunking: level 1 = whole section (parent), level 2 = paragraph windows (child).

Children are what gets embedded and retrieved; the parent is what gets handed to the LLM when a
child wins, so answers keep the surrounding argument without embedding the same text twice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.ingest.parser import ParsedSection

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


@dataclass
class Chunk:
    level: int
    text: str
    page: int
    heading: str
    ordinal: int
    token_count: int
    parent_ordinal: Optional[int] = None


def _windows(text: str, max_tokens: int, overlap: int) -> list[str]:
    sentences = SENT_SPLIT.split(text)
    out, cur, cur_tok = [], [], 0
    for sent in sentences:
        st = approx_tokens(sent)
        if cur and cur_tok + st > max_tokens:
            out.append(" ".join(cur).strip())
            keep, keep_tok = [], 0
            for s in reversed(cur):
                t = approx_tokens(s)
                if keep_tok + t > overlap:
                    break
                keep.insert(0, s)
                keep_tok += t
            cur, cur_tok = keep, keep_tok
        cur.append(sent)
        cur_tok += st
    if cur:
        out.append(" ".join(cur).strip())
    return [w for w in out if w]


def chunk_sections(sections: list[ParsedSection], max_tokens: int = 350,
                   parent_tokens: int = 1200, overlap: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in sections:
        text = (sec.text or "").strip()
        if not text:
            continue
        if sec.content_type == "table" or approx_tokens(text) <= parent_tokens:
            parents = [text]
        else:
            parents = _windows(text, parent_tokens, overlap * 2)
        for ptext in parents:
            parent_ordinal = len(chunks)
            chunks.append(Chunk(level=0, text=ptext, page=sec.page_start, heading=sec.heading,
                                ordinal=parent_ordinal, token_count=approx_tokens(ptext)))
            children = [ptext] if approx_tokens(ptext) <= max_tokens else _windows(ptext, max_tokens, overlap)
            for i, ctext in enumerate(children):
                chunks.append(Chunk(level=1, text=ctext, page=sec.page_start, heading=sec.heading,
                                    ordinal=len(chunks), token_count=approx_tokens(ctext),
                                    parent_ordinal=parent_ordinal))
    return chunks
