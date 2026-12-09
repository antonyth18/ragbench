"""Splitting documents into chunks.

Every chunk keeps the character span [start, end) it came from, so relevance can
be decided by comparing offsets with gold spans, independently of the chunker.
The span always points at real document text; `text` is what gets indexed, and
may differ from the span's text (the section chunker can prepend the heading).

Chunkers:
    fixed     windows of `size` characters, `overlap` shared (ignores structure)
    sentence  whole sentences packed greedily up to `max_size` characters
    section   one chunk per section of an Act; long sections split at sentences
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

from .config import ChunkerConfig
from .corpus import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str
    label: str = ""  # section heading, for the section chunker


def chunk_documents(documents: dict[str, Document], cfg: ChunkerConfig) -> list[Chunk]:
    """Chunk all documents in doc_id order, so the chunk list is the same on every run."""
    chunks: list[Chunk] = []
    for doc_id in sorted(documents):
        doc = documents[doc_id]
        if cfg.type == "fixed":
            chunks.extend(fixed_chunks(doc, cfg.size, cfg.overlap))
        elif cfg.type == "sentence":
            chunks.extend(sentence_chunks(doc, cfg.max_size, cfg.overlap_sentences))
        elif cfg.type == "section":
            chunks.extend(section_chunks(doc, cfg.max_size, cfg.include_heading))
        else:  # pragma: no cover - config validation makes this unreachable
            raise ValueError(f"Unknown chunker type: {cfg.type}")
    return chunks


def fingerprint(chunks: list[Chunk]) -> str:
    """SHA-256 over every chunk's id, span and indexed text: equal fingerprints mean equal chunks."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(json.dumps([c.chunk_id, c.start, c.end, c.text], ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


# --- fixed ---------------------------------------------------------------------

def fixed_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Fixed windows of `size` characters; each window starts `size - overlap` after the last.

    Windows may cut through words. That is the point of this baseline: it ignores
    the document's structure entirely.
    """
    step = size - overlap
    text = doc.text
    chunks: list[Chunk] = []
    start = 0
    while True:
        end = min(start + size, len(text))
        chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, start, end, text[start:end]))
        if end == len(text):
            return chunks
        start += step


# --- sentences -------------------------------------------------------------------

# Words after which a full stop does not end a sentence (compared lower-case).
ABBREVIATIONS = frozenset(
    "s ss sec no nos cl art sub-s i.e e.g viz etc rs govt ibid vol p pp ch sch "
    "mr mrs dr st co ltd v vs illus".split()
)
# A stop, then spaces, an optional opening quote or bracket, and a capital letter or digit.
_STOP = re.compile(r"[.?!](?=[ \t]+[\"'“‘(\[]?[A-Z0-9])")
_WORD_BEFORE = re.compile(r"[\w.\-]+$")
_SECTION_NUMBER = re.compile(r"\d+[A-Z]{0,2}")


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _ends_sentence(text: str, line_start: int, stop: int) -> bool:
    m = _WORD_BEFORE.search(text, line_start, stop)
    word = m.group(0) if m else ""
    if not word:
        return True
    if word.lower() in ABBREVIATIONS:
        return False
    if _SECTION_NUMBER.fullmatch(word):  # "section 7. The", "66A. Then"
        return False
    if len(word) == 1 and word.isalpha():  # initials: "A. B. Smith"
        return False
    return True


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentence spans in text[start:end], as absolute offsets with surrounding whitespace trimmed.

    A boundary is any line break, or . ? ! followed by spaces and then an optional
    quote/bracket and a capital letter or digit, unless the word before the stop is
    a legal abbreviation ("s.", "No.", "i.e."), a section number ("7.", "66A.") or a
    single letter.
    """
    end = len(text) if end is None else end
    spans: list[tuple[int, int]] = []

    def add(s: int, e: int) -> None:
        s, e = _trim(text, s, e)
        if e > s:
            spans.append((s, e))

    line_start = start
    while line_start < end:
        nl = text.find("\n", line_start, end)
        line_end = end if nl == -1 else nl
        piece = line_start
        for m in _STOP.finditer(text, line_start, line_end):
            if _ends_sentence(text, line_start, m.start()):
                add(piece, m.end())
                piece = m.end()
        add(piece, line_end)
        line_start = line_end + 1
    return spans


def _split_long(span: tuple[int, int], max_size: int) -> list[tuple[int, int]]:
    """Cut a span longer than max_size into the fewest equal parts that fit (extra characters go last)."""
    s, e = span
    length = e - s
    if length <= max_size:
        return [span]
    n = math.ceil(length / max_size)
    base, extra = divmod(length, n)
    sizes = [base] * (n - extra) + [base + 1] * extra
    parts, pos = [], s
    for size in sizes:
        parts.append((pos, pos + size))
        pos += size
    return parts


def pack_spans(spans: list[tuple[int, int]], max_size: int, overlap: int = 0) -> list[tuple[int, int]]:
    """Greedily group consecutive spans into chunks covering at most max_size characters.

    A span longer than max_size is first cut into equal parts. With overlap n, the
    next chunk starts with the previous chunk's last n spans, but always advances
    by at least one span and always includes at least one new span.
    """
    units = [p for sp in spans for p in _split_long(sp, max_size)]
    out: list[tuple[int, int]] = []
    first = 0
    while first < len(units):
        last = first
        while last + 1 < len(units) and units[last + 1][1] - units[first][0] <= max_size:
            last += 1
        out.append((units[first][0], units[last][1]))
        if last == len(units) - 1:
            break
        nxt = max(last + 1 - overlap, first + 1)
        while nxt <= last and units[last + 1][1] - units[nxt][0] > max_size:
            nxt += 1  # drop overlap sentences until the first new sentence fits
        first = nxt
    return out


def sentence_chunks(doc: Document, max_size: int, overlap_sentences: int = 0) -> list[Chunk]:
    spans = pack_spans(sentence_spans(doc.text), max_size, overlap_sentences)
    return [
        Chunk(f"{doc.doc_id}#{n}", doc.doc_id, s, e, doc.text[s:e])
        for n, (s, e) in enumerate(spans)
    ]


# --- sections --------------------------------------------------------------------

# An unindented section heading: "7. Title", "66A. Title", "3.Title", "76-123. [Repealed.]".
_HEADING = re.compile(r"\d+[A-Z]{0,2}(?:-\d+[A-Z]{0,2})?\.[ \t]*[\[“\"'(A-Z]")
LEAD_IN_MAX = 300  # text before a section shorter than this joins the section
LABEL_MAX = 200


def _lines(text: str) -> list[tuple[int, int]]:
    """(start, end) of every line, end excluding the newline."""
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, pos + len(line)))
        pos += len(line) + 1
    return out


def section_chunks(doc: Document, max_size: int, include_heading: bool = True) -> list[Chunk]:
    """One chunk per section; sections longer than max_size are split at sentence boundaries.

    A section starts at an unindented heading line. Indented lines (footnotes) stay
    with the section they follow. Unindented, heading-free text just before a
    heading (Act title, chapter title, group heading) joins that section when it is
    shorter than 300 characters. Any other text outside a section (a long preamble)
    becomes a chunk of its own, with an empty label.
    """
    text = doc.text
    lines = _lines(text)
    is_heading = [_HEADING.match(text, s, e) is not None for s, e in lines]
    blank = [not text[s:e].strip() for s, e in lines]
    indented = [e > s and text[s].isspace() and not blank[i] for i, (s, e) in enumerate(lines)]

    # pieces: (start line, heading line or None)
    starts: list[tuple[int, int | None]] = []
    prev_floor = 0  # lead-in may not reach into an earlier section's first line
    for h, flag in enumerate(is_heading):
        if not flag:
            continue
        first, size = h, 0
        # unindented lines directly above the heading (a group heading), then whole blocks
        i = h - 1
        while True:
            j = i
            while j >= prev_floor and blank[j]:
                j -= 1
            block_end = j
            while j >= prev_floor and not blank[j]:
                j -= 1
            block = range(j + 1, block_end + 1)
            if not block or (starts and j + 1 <= prev_floor):
                break  # nothing left, or the block runs into the previous section's body
            if any(indented[k] or is_heading[k] for k in block):
                break
            block_chars = lines[block_end][1] - lines[j + 1][0]
            if size + block_chars >= LEAD_IN_MAX:
                break
            size += block_chars
            first = j + 1
            i = j
        starts.append((first, h))
        prev_floor = h + 1
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, None))

    chunks: list[Chunk] = []
    for n, (first, heading) in enumerate(starts):
        stop = lines[starts[n + 1][0]][0] if n + 1 < len(starts) else len(text)
        s, e = _trim(text, lines[first][0], stop)
        if e <= s:
            continue
        label = text[lines[heading][0] : lines[heading][1]].strip()[:LABEL_MAX] if heading is not None else ""
        if e - s <= max_size:
            parts = [(s, e)]
        else:
            parts = pack_spans(sentence_spans(text, s, e), max_size)
        h_start, h_end = lines[heading] if heading is not None else (0, 0)
        for ps, pe in parts:
            body = text[ps:pe]
            if include_heading and heading is not None and not (ps <= h_start and h_end <= pe):
                body = label + "\n" + body
            chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, ps, pe, body, label))
    return chunks
