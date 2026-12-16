"""Chunkers: how documents are cut into retrievable pieces.

Two strategies live here:

1. `chunk_document` — a plain *recursive character splitter* (the "naive" default).
   It prefers to cut at paragraph breaks, then line breaks, then sentence ends, then
   spaces, and packs the pieces into chunks of at most `chunk_size` characters with a
   small overlap so that a sentence cut at a boundary still appears whole somewhere.

2. `parent_child_chunks` — for small-to-big (parent-document) retrieval. Documents are
   split into *parent* sections at Markdown headings (# and ##), and every parent is cut
   into small *child* chunks. Children are matched; parents are returned.

Every chunk is an exact substring of the document text, so nothing is invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_patterns.core.types import Chunk, Document

SEPARATORS = ["\n\n", "\n", ". ", " "]
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Recursive character splitting
# ---------------------------------------------------------------------------


def _split_into_units(text: str, start: int, end: int, size: int, seps: list[str]) -> list[tuple[int, int]]:
    """Split text[start:end] into spans no longer than `size`, cutting at the first
    separator that works (paragraph, line, sentence, word, then a hard cut)."""
    if end - start <= size:
        return [(start, end)]
    if not seps:
        return [(s, min(s + size, end)) for s in range(start, end, size)]
    sep, rest = seps[0], seps[1:]
    pieces: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        idx = text.find(sep, pos, end)
        if idx == -1:
            pieces.append((pos, end))
            break
        pieces.append((pos, idx + len(sep)))  # keep the separator with the piece before it
        pos = idx + len(sep)
    units: list[tuple[int, int]] = []
    for s, e in pieces:
        if e - s <= size:
            units.append((s, e))
        else:
            units.extend(_split_into_units(text, s, e, size, rest))
    return units


def _pack_units(units: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Greedily pack consecutive units into spans of at most `size` characters.
    Each new span starts with the trailing units of the previous one (up to `overlap` chars)."""
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(units):
        j = i
        while j + 1 < len(units) and units[j + 1][1] - units[i][0] <= size:
            j += 1
        spans.append((units[i][0], units[j][1]))
        if j + 1 >= len(units):
            break
        k = j + 1  # first unit of the next span, then step back to create the overlap
        while k - 1 > i and units[j][1] - units[k - 1][0] <= overlap:
            k -= 1
        i = k
    return spans


def split_text_spans(text: str, chunk_size: int = 800, overlap: int = 100) -> list[tuple[int, int]]:
    """Return (start, end) character spans covering `text`."""
    units = _split_into_units(text, 0, len(text), chunk_size, SEPARATORS)
    spans = []
    for s, e in _pack_units(units, chunk_size, overlap):
        # trim surrounding whitespace but keep exact substring offsets
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
    return spans


def _headings(text: str) -> list[tuple[int, int, str]]:
    """(offset, level, heading text) for every Markdown heading."""
    return [(m.start(), len(m.group(1)), m.group(2).strip()) for m in HEADING_RE.finditer(text)]


def _section_at(headings: list[tuple[int, int, str]], offset: int, default: str) -> str:
    current = default
    for pos, _level, title in headings:
        if pos <= offset:
            current = title
        else:
            break
    return current


def chunk_document(doc: Document, chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Naive chunking: recursive character splitting over the whole document body."""
    headings = _headings(doc.text)
    chunks = []
    for n, (s, e) in enumerate(split_text_spans(doc.text, chunk_size, overlap)):
        chunks.append(
            Chunk(
                id=f"{doc.id}#c{n:02d}",
                doc_id=doc.id,
                title=doc.title,
                section=_section_at(headings, s, doc.title),
                text=doc.text[s:e],
                metadata={"start": s, "end": e, "category": doc.metadata.get("category", "")},
            )
        )
    return chunks


def chunk_corpus(docs: list[Document], chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, chunk_size, overlap)]


# ---------------------------------------------------------------------------
# Parent / child chunking (small-to-big)
# ---------------------------------------------------------------------------


@dataclass
class Section:
    title: str
    start: int
    end: int


def split_sections(doc: Document, max_level: int = 2) -> list[Section]:
    """Cut a document at headings of level <= max_level (#, ##). Text before the first
    such heading becomes an introduction section."""
    cuts = [(pos, title) for pos, level, title in _headings(doc.text) if level <= max_level]
    sections: list[Section] = []
    if not cuts or cuts[0][0] > 0:
        first_end = cuts[0][0] if cuts else len(doc.text)
        sections.append(Section(doc.title, 0, first_end))
    for i, (pos, title) in enumerate(cuts):
        end = cuts[i + 1][0] if i + 1 < len(cuts) else len(doc.text)
        sections.append(Section(title, pos, end))
    # A level-1 title followed directly by a level-2 heading gives a near-empty section:
    # merge sections with almost no text into the next one.
    merged: list[Section] = []
    carry_start: int | None = None
    for sec in sections:
        body = doc.text[sec.start : sec.end]
        if len(HEADING_RE.sub("", body).strip()) < 40 and sec is not sections[-1]:
            carry_start = sec.start if carry_start is None else carry_start
            continue
        if carry_start is not None:
            sec = Section(sec.title, carry_start, sec.end)
            carry_start = None
        merged.append(sec)
    return merged


def parent_child_chunks(
    doc: Document,
    parent_max_chars: int = 3000,
    child_size: int = 300,
    child_overlap: int = 50,
) -> tuple[list[Chunk], list[Chunk]]:
    """Return (parents, children). Each child has metadata["parent_id"]."""
    headings = _headings(doc.text)
    parents: list[Chunk] = []
    children: list[Chunk] = []
    p_index = 0
    for sec in split_sections(doc):
        # Very long sections are split into several parents (no overlap needed here).
        sec_text = doc.text[sec.start : sec.end]
        for ps, pe in split_text_spans(sec_text, parent_max_chars, 0):
            p_start, p_end = sec.start + ps, sec.start + pe
            parent = Chunk(
                id=f"{doc.id}#s{p_index:02d}",
                doc_id=doc.id,
                title=doc.title,
                section=sec.title,
                text=doc.text[p_start:p_end],
                metadata={"start": p_start, "end": p_end, "kind": "parent"},
            )
            parents.append(parent)
            for c_index, (cs, ce) in enumerate(split_text_spans(parent.text, child_size, child_overlap)):
                abs_s = p_start + cs
                children.append(
                    Chunk(
                        id=f"{parent.id}.c{c_index:02d}",
                        doc_id=doc.id,
                        title=doc.title,
                        section=_section_at(headings, abs_s, doc.title),
                        text=parent.text[cs:ce],
                        metadata={"parent_id": parent.id, "kind": "child"},
                    )
                )
            p_index += 1
    return parents, children
