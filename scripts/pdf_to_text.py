#!/usr/bin/env python3
"""Convert the India Code PDFs in corpora/indian_acts/raw/ into clean corpus text.

    pip install pypdf
    python scripts/pdf_to_text.py            # all Acts
    python scripts/pdf_to_text.py rti_act_2005 --keep-objects-and-reasons

For every Act this writes:

    raw/<name>.raw.txt        pypdf's text, page by page (pages separated by a form feed, \\f)
    raw/<name>.removals.txt   removal report: everything removed, with before/after context
    docs/<name>.txt           the cleaned text used by ragbench

Cleaning only REMOVES noise and REPAIRS line breaks; it never rewrites the legal
wording. After cleaning, the script checks that the text of each cleaned file
appears, in the same order, in the raw extraction, and that the raw text is
exactly the cleaned text plus everything listed in the removal report.

Cleaning rules (in the order they are applied):

 1. Page furniture: the page number on the first line of each page, the
    "IndiaCode" watermark on the last line (also when glued to the end of a text
    line), lines made only of underscores, and whitespace-only lines.
 2. Footnotes: the text set in small type (< 10 pt) below the lowest line of body
    text on a page, starting with a numbered line ("1. Subs. by ..."). The block
    found by font size must match the last lines of the page text exactly, or the
    script stops. Footnotes holding amendment text (Subs./Ins./Added/omitted/rep./
    amended ...) are kept; others (cross-references such as "See s. 138, infra.",
    commencement dates, editorial notes) are removed. A kept footnote is moved to
    the end of the section in which its page ends (so it does not split a sentence
    that runs over the page break) and indented by four spaces, so that its
    "1. Subs. by ..." cannot be mistaken for a section heading. Footnotes of
    different pages are separated by a blank line (numbering restarts per page).
    An unnumbered note marked "*." just above footnote 1 belongs to the block.
 3. Front matter: everything before the Act's own title ("THE ... ACT, 2005"
    followed by "ACT NO. ..."), i.e. the cover page, the list of amending Acts,
    the list of abbreviations and the ARRANGEMENT OF SECTIONS table of contents.
 4. Back matter: the "STATEMENT OF OBJECTS AND REASONS" printed after the Act
    (not part of the enacted text; its numbered paragraphs would look like
    section headings). Keep it with --keep-objects-and-reasons.
 5. Inline footnote markers in the text of the Act (not in footnotes). A marker is a
    number printed as a superscript: found from the PDF's font data, a fragment of
    digits set at least 1.5 pt smaller than, and raised at least 1 pt above, the text
    next to it. Real numbers (section numbers, years, "66A", sums in illustrations)
    are set at text size on the baseline and are never touched. Removed:
      - amendment brackets: a superscript number directly followed by "[" ("1[")
        and the "]" that closes it (found by bracket matching across lines/pages);
      - omission marks: a superscript number followed by asterisks ("2***",
        "7* * * * *"), or a bracket holding only asterisks ("4[***]");
      - other superscript numbers, glued to words ("date1", "received.4", "18721",
        "1151." -> "151."); where the mark was the only thing between two words
        ("injury2caused") a space takes its place;
      - a "]" that closes nothing (the PDF omits the opening mark, IT Act s. 52D).
    A space left in front of . , ; : by a removal is dropped. Plain brackets
    ("[15th June, 2005.]", "[Omitted.]") and asterisks at text size are kept.
 6. Whitespace: runs of spaces inside a line become one space; trailing spaces go.
 7. Line joining: lines broken by the PDF layout are joined with a space. A new
    line is kept only where a new unit starts: a section heading, a numbered
    sub-section / clause "(1)", "(a)", "(ia)", "(ii)", a proviso ("Provided"),
    "Explanation", "Illustration(s)", "Exception", a CHAPTER / PART / SCHEDULE
    line, an all-capitals title line, a "[" line after a title, a line after a bare
    "Illustrations" / "Explanation" line, or a capitalised line after a line ending
    in . ; : * or a dash, optionally followed by a superscript mark ("received.4"),
    but not after an abbreviation such as "s." or "No.". A section heading also
    starts a new unit after a group heading ("Contracts which must be performed");
    a heading wrapped over two lines is joined back together.
 8. Hyphenation: a line ending in a hyphen right after a letter or digit is joined
    to the next line WITHOUT a space and the hyphen is kept ("sub-" + "section" ->
    "sub-section", "24-10-" + "2019" -> "24-10-2019"). These PDFs break lines only
    at real hyphens, so no hyphen is removed. Every such join is listed in the
    report. A line ending in a dash (— or –) is joined without a space.
 9. Section headings: "7. Disposal of request.—(1) Subject to ..." is split into
    a heading line "7. Disposal of request." and a body line "(1) Subject to ...".
    The dash between heading and body is removed (and listed in the report).
    A blank line is put before each section heading, CHAPTER line and SCHEDULE. A
    group heading (a short unpunctuated line just before a section heading, as in
    the Contract Act) is kept on its own line just above that heading.
10. Output: UTF-8, "\\n" line endings, one trailing newline.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

try:
    import pypdf
except ImportError:  # pragma: no cover
    sys.exit("pypdf is needed for this step: pip install pypdf")

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpora" / "indian_acts"
RAW = CORPUS / "raw"
DOCS = CORPUS / "docs"

# name -> (pdf file in raw/, expected title words used to check the mapping)
ACTS = {
    "rti_act_2005": ("A2005-22.pdf", "RIGHT TO INFORMATION ACT, 2005"),
    "consumer_protection_2019": ("A2019-35.pdf", "CONSUMER PROTECTION ACT, 2019"),
    "it_act_2000": ("A2000-21.pdf", "INFORMATION TECHNOLOGY ACT, 2000"),
    "contract_act_1872": ("a1872-9.pdf", "INDIAN CONTRACT ACT, 1872"),
}

SMALL_MAX_PT = 10.5  # body text is 11-12 pt; footnotes 9-10 pt; superscripts 5-8 pt
# a superscript is at least this much smaller than, and raised above, the text next to it
SUP_SMALLER_PT = 1.5
SUP_RAISED_PT = 1.0
WARNINGS: list[str] = []
WATERMARK = "IndiaCode"

# --------------------------------------------------------------------------- patterns

MARK = r"(?:\d+\[)?"  # an amendment mark such as "3[" in front of a unit
SECTION_RE = re.compile(rf"^{MARK}\d+[A-Z]{{0,2}}\.\s?\[?[“‘\"A-Z0-9]")
# heading + dash + body, e.g. "7. Disposal of request.—(1) Subject ..."
HEADING_SPLIT_RE = re.compile(rf"^({MARK}\d+[A-Z]{{0,2}}\.\s?[^—–]+?\.\]?)\s*[—–]\s*(.*)$")
# a line that holds a whole heading and its dash: "37. Obligation of parties to contracts.—The ..."
INLINE_HEADING_RE = re.compile(rf"^{MARK}\d+[A-Z]{{0,2}}\.\s?\[?[“‘\"A-Z][^—–]{{0,250}}?\.\]?\s*[—–]")
# a heading line in the cleaned output (used for counting)
HEADING_LINE_RE = re.compile(rf"^{MARK}(\d+[A-Z]{{0,2}})\.\s?\S.*$")
ITEM_RE = re.compile(rf"^{MARK}\((?:\d+[A-Z]{{0,2}}|[a-z]{{1,3}}|[ivxlc]+)\)")
KEYWORD_RE = re.compile(
    rf"^{MARK}\[?(?:Provided|Explanation|Illustrations?\b|Exception|CHAPTER|PART\s+[IVXLC]+|"
    r"(?:THE\s+)?(?:FIRST|SECOND|THIRD|FOURTH|FIFTH)?\s*SCHEDULE|Sl\. No\.)"
)
# a line holding only "Illustrations", "Explanation." etc.
BARE_KEYWORD_RE = re.compile(rf"^{MARK}\[?(?:Illustrations?|Explanations?|Exceptions?)\.?\]?$")
CHAPTER_RE = re.compile(rf"^{MARK}\[?CHAPTER\b")
SCHEDULE_RE = re.compile(rf"^{MARK}\[?(?:THE\s+\w+\s+)?SCHEDULE\b")
TITLE_RE = re.compile(r"^THE [A-Z ,]+ACT, \d{4}$")
ACTNO_RE = re.compile(r"^ACT NO\. ")
SOR_RE = re.compile(r"^STATEMENT OF OBJECTS AND REASONS")
FOOTNOTE_START_RE = re.compile(r"^(\d+)\.\s*\S")
STAR_NOTE_RE = re.compile(r"^\*+\.\s*\S")
REPEALED_SECTION_RE = re.compile(rf"^{MARK}\d+[A-Z]?\.\s?\[[^\]]+\]")
# "*": omission marks "3* * *"; trailing digits: a superscript footnote mark ("received.4")
TERMINAL_RE = re.compile(r"[.;:—–*][\]’”)]*\d{0,2}$")
ABBREVIATIONS = {
    "s.", "ss.", "S.", "Ss.", "No.", "Nos.", "Pt.", "pt.", "p.", "Sch.", "Cl.", "cl.", "cls.",
    "Art.", "viz.", "e.g.", "i.e.", "Rs.", "Reg.", "Ch.", "Govt.", "dt.", "Ins.", "Subs.",
    "Notifn.", "rep.", "Rep.", "Sl.", "ibid.,",
}
AMENDMENT_RE = re.compile(
    r"\b(?:Subs|Sub|subs|Ins|ins|Added|added|Omitted|omitted|Rep|rep|repealed|"
    r"inserted|substituted|amended|renumbered|Renumbered)\b"
)


def norm_ws(s: str) -> str:
    return re.sub(r"[ \t ]+", " ", s).strip()


def is_caps_line(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters)


def last_token(s: str) -> str:
    parts = s.split()
    return parts[-1] if parts else ""


def is_abbreviation(tok: str) -> bool:
    tok = tok.rstrip("])’”")
    if tok in ABBREVIATIONS:
        return True
    # tokens with inner dots ("A.O.", "w.e.f.", "S.O.", "G.S.R.") or a single lower-case letter
    return bool(re.fullmatch(r"(?:[A-Za-z]{1,3}\.){2,}", tok) or re.fullmatch(r"[a-z]\.", tok))


# --------------------------------------------------------------------------- page reading


@dataclass
class Page:
    number: int
    # body lines after page furniture and footnotes are removed, each with one
    # superscript flag per character
    lines: list[tuple[str, list[bool]]]
    footnotes: list[str] = field(default_factory=list)  # one entry per footnote, joined
    removed: list[tuple[str, str]] = field(default_factory=list)  # (category, line)


def small_type_text(page) -> str:
    """All text on the page set in small type (< 10.5 pt), in reading order, without whitespace."""
    frags: list[str] = []

    def visit(text, cm, tm, font_dict, font_size):
        scale = math.hypot(tm[0], tm[1]) * math.hypot(cm[0], cm[1])
        if font_size * (scale or 1.0) < SMALL_MAX_PT:
            frags.append(text)

    page.extract_text(visitor_text=visit)
    return re.sub(r"[\s—–]+", "", "".join(frags))


def superscript_flags(page, where: str) -> tuple[str, list[bool]]:
    """The page text from pypdf, and for each character whether it is a superscript digit.

    A fragment of digits is a superscript when it is at least SUP_SMALLER_PT smaller
    than, and at least SUP_RAISED_PT higher than, the text fragment before or after it.
    """
    frags: list[tuple[float, float, str]] = []

    def visit(text, cm, tm, font_dict, font_size):
        if text:
            scale = math.hypot(tm[0], tm[1]) * math.hypot(cm[0], cm[1])
            y = cm[1] * tm[4] + cm[3] * tm[5] + cm[5]
            frags.append((font_size * (scale or 1.0), y, text))

    text = page.extract_text(visitor_text=visit)
    char_flags: list[bool] = []
    for k, (size, y, t) in enumerate(frags):
        sup = False
        if re.fullmatch(r"\s*\d+\s*", t):
            before = next((f for f in reversed(frags[:k]) if f[2].strip()), None)
            after = next((f for f in frags[k + 1 :] if f[2].strip()), None)
            sup = any(
                f and abs(f[1] - y) < 8 and f[0] - size >= SUP_SMALLER_PT and y - f[1] >= SUP_RAISED_PT
                for f in (before, after)
            )
        char_flags.extend(sup and c.isdigit() for c in t if not c.isspace())
    # the visitor fragments and the extracted text hold the same characters in the
    # same order (whitespace aside); map the flags onto the extracted text
    if re.sub(r"\s", "", "".join(t for _, _, t in frags)) != re.sub(r"\s", "", text):
        raise RuntimeError(f"{where}: font data does not line up with the extracted text")
    flags_iter = iter(char_flags)
    return text, [False if c.isspace() else next(flags_iter) for c in text]


def numbered(line: str) -> int | None:
    m = FOOTNOTE_START_RE.match(line.strip())
    return int(m.group(1)) if m else None


def split_footnotes(lines: list[str], small: str, where: str) -> tuple[list[str], list[str]]:
    """Split page lines into (body, footnote lines).

    Footnote numbering restarts at 1 on every page, so the footnote block is the
    last line starting "1." up to the end of the page. It is accepted only if the
    footnotes in it are numbered 1, 2, 3, ... and the whole block is set in small
    type (it occurs in the page's small-type text).
    """
    starts = [k for k, line in enumerate(lines) if numbered(line) == 1]
    if not starts:
        return lines, []
    k = starts[-1]
    # an unnumbered note marked "*." may come before footnote 1 ("*. Vide Notifn. ...")
    for j in range(k - 1, max(k - 6, -1), -1):
        if STAR_NOTE_RE.match(lines[j].strip()):
            if re.sub(r"[\s—–]+", "", "".join(lines[j:])) in small:
                k = j
            break
    region = lines[k:]
    nums = [n for n in (numbered(l) for l in region) if n is not None]
    sequential = nums == list(range(1, len(nums) + 1))
    # dashes are ignored: some footnotes print their dashes in body-size type
    small_type = re.sub(r"[\s—–]+", "", "".join(region)) in small
    if sequential and small_type:
        return lines[:k], region
    WARNINGS.append(
        f"{where}: last '1.' line not taken as a footnote block "
        f"(sequential={sequential}, small type={small_type}): {lines[k].strip()[:70]!r}"
    )
    return lines, []


def join_footnotes(lines: list[str]) -> list[str]:
    notes: list[str] = []
    expected = 1
    for line in lines:
        line = norm_ws(line)
        if not line:
            continue
        if not notes or STAR_NOTE_RE.match(line) or numbered(line) == expected:
            notes.append(line)
            expected += numbered(line) == expected
        else:
            notes[-1] = join_two(notes[-1], line)
    return notes


def is_amendment_note(note: str) -> bool:
    body = re.sub(r"^\d+\.\s*", "", note)
    body = re.sub(r"[“‘\"][^”’\"]*[”’\"]", "", body)  # ignore quoted words
    # the amendment word must come early: "Subs. by ...", "The words '...' omitted by ..."
    m = AMENDMENT_RE.search(body)
    return bool(m and m.start() < 80)


def read_pages(pdf: Path) -> tuple[list[str], list[Page]]:
    reader = pypdf.PdfReader(str(pdf))
    raw_pages: list[str] = []
    pages: list[Page] = []
    for i, p in enumerate(reader.pages, start=1):
        text, flags = superscript_flags(p, f"{pdf.name} p{i}")
        raw_pages.append(text)
        lines: list[tuple[str, list[bool]]] = []
        pos = 0
        for line in text.split("\n"):
            lines.append((line, flags[pos : pos + len(line)]))
            pos += len(line) + 1
        page = Page(number=i, lines=[])
        # rule 1: page number on the first line, watermark on the last line
        if lines and lines[0][0].strip() == str(i):
            page.removed.append(("page number", lines.pop(0)[0]))
        while lines and not lines[-1][0].strip():
            lines.pop()
        if lines and lines[-1][0].rstrip().endswith(WATERMARK):
            last, last_flags = lines.pop()
            last = last.rstrip()
            page.removed.append(("watermark", WATERMARK))
            rest = last[: -len(WATERMARK)]
            if rest.strip():
                lines.append((rest, last_flags[: len(rest)]))
        # rule 2: footnotes
        body, notes = split_footnotes([l for l, _ in lines], small_type_text(p), f"{pdf.name} p{i}")
        for note in join_footnotes(notes):
            if is_amendment_note(note):
                page.footnotes.append(note)
            else:
                page.removed.append(("footnote (not amendment)", note))
        for line, line_flags in lines[: len(body)]:
            if not line.strip():
                continue
            if re.fullmatch(r"\s*_+\s*", line):
                page.removed.append(("underscore rule", line))
                continue
            if WATERMARK in line:
                raise RuntimeError(f"watermark inside page {i}: {line!r}")
            page.lines.append((line, line_flags))
        pages.append(page)
    return raw_pages, pages


# --------------------------------------------------------------------------- inline markers


@dataclass
class MarkerRemoval:
    kind: str
    removed: str
    page: int
    before: str  # context in the original line
    after: str  # the same place after cleaning


SENTINEL_BASE = 0xE000  # private-use characters mark removal points while a line is rebuilt


def strip_markers(
    stream: list[tuple[str, list[bool], int]], name: str
) -> tuple[list[tuple[str, int]], list[MarkerRemoval]]:
    """Rule 5: remove inline footnote markers from the body lines, in document order."""
    stack: list[tuple[str, int, str]] = []  # ("A" amendment / "P" plain bracket, page, context)
    out: list[tuple[str, int]] = []
    removals: list[MarkerRemoval] = []
    for text, flags, pg in stream:
        res: list[str] = []
        found: list[tuple[str, str, int, int]] = []  # kind, removed, start, end in `text`

        def drop(kind: str, start: int, end: int) -> None:
            res.append(chr(SENTINEL_BASE + len(found)))
            found.append((kind, text[start:end], start, end))

        i, n = 0, len(text)
        while i < n:
            c = text[i]
            if flags[i]:
                j = i
                while j < n and flags[j]:
                    j += 1
                if j < n and text[j] == "[":
                    j += 1
                    inner = re.match(r"[\s*]*\*[\s*]*(?=\])", text[j:])
                    if inner:  # "4[***]"
                        j += inner.end()
                        stack.append(("A", pg, text[i:j]))
                        drop("omission mark", i, j)
                    else:
                        stack.append(("A", pg, text[i:j]))
                        drop("amendment bracket (opening)", i, j)
                else:
                    stars = re.match(r"\s*\*(?:\s*\*)*", text[j:])
                    if stars:  # "2***", "7* * * * *"
                        j += stars.end()
                        drop("omission mark", i, j)
                    else:
                        drop("superscript footnote number", i, j)
                        # "injury2caused": the mark was the only thing between two words
                        prev = next((ch for ch in reversed(res) if not 0xE000 <= ord(ch) <= 0xF8FF), "")
                        if prev.isalpha() and j < n and text[j].isalpha():
                            res.append(" ")
                i = j
                continue
            if c == "[":
                stack.append(("P", pg, text[i : i + 30]))
            elif c == "]":
                if not stack:
                    # the PDF closes an amendment whose opening mark it does not print
                    WARNINGS.append(f"{name} p{pg}: removed ']' that has no opening bracket: {text.strip()[:70]!r}")
                    drop("amendment bracket (closing, no opening in the PDF)", i, i + 1)
                    i += 1
                    continue
                if stack.pop()[0] == "A":
                    drop("amendment bracket (closing)", i, i + 1)
                    i += 1
                    continue
            res.append(c)
            i += 1

        new = "".join(res)
        if found:
            # a removal must not leave a space in front of punctuation ("India 1***." -> "India.")
            new = re.sub(r"(?<=[\w’”)\]])\s*([\ue000-\uf8ff]+)\s*(?=[.,;:])", r"\1", new)
            new = norm_ws(new)
            for k, (kind, removed, start, end) in enumerate(found):
                at = new.index(chr(SENTINEL_BASE + k))
                after = re.sub(r"[\ue000-\uf8ff]", "", new[max(0, at - 40) : at]) + "‸" + \
                    re.sub(r"[\ue000-\uf8ff]", "", new[at + 1 : at + 41])
                before = norm_ws(text[max(0, start - 40) : start]) + " ⟦" + removed.strip() + "⟧ " + \
                    norm_ws(text[end : end + 40])
                removals.append(MarkerRemoval(kind, removed.strip(), pg, before, norm_ws(after)))
            new = re.sub(r"[\ue000-\uf8ff]", "", new)
        new = norm_ws(new)
        if new:
            out.append((new, pg))
    for kind, pg, ctx in stack:
        if kind == "A":
            WARNINGS.append(f"{name} p{pg}: amendment bracket never closed: {ctx!r}")
    return out, removals


# --------------------------------------------------------------------------- joining

HYPHEN_JOINS: list[str] = []


def join_two(prev: str, line: str) -> str:
    if re.search(r"\w-$", prev) and re.match(r"\w", line):
        HYPHEN_JOINS.append(f"{last_token(prev)}{line.split()[0]}")
        return prev + line
    if prev.endswith(("—", "–")):
        return prev + line
    return prev + " " + line


def starts_unit(prev: str | None, line: str) -> bool:
    """Should `line` start a new paragraph rather than continue `prev`?"""
    if prev is None:
        return True
    prev_terminal = bool(TERMINAL_RE.search(prev)) and not is_abbreviation(last_token(prev))
    prev_open = prev_terminal or prev.endswith((",", "]")) or re.search(r"\b(?:and|or)$", prev)
    prev_caps = is_caps_line(prev)

    if (
        SECTION_RE.match(prev) and not re.search("[—–]", prev) and len(prev) < 300
        and not REPEALED_SECTION_RE.match(prev) and INLINE_HEADING_RE.match(prev + " " + line)
    ):
        # a heading wrapped over two lines whose first line ends in "." ("174. ... pledged." /
        # "Presumption in case of subsequent advances.—The pawnee ...")
        return False
    if is_caps_line(line):
        if prev_caps:
            # a long title wrapped over two lines is joined, except after a CHAPTER / title / ACT NO. line
            return bool(
                CHAPTER_RE.match(prev) or TITLE_RE.match(prev) or ACTNO_RE.match(prev)
                or SCHEDULE_RE.match(prev) or prev.endswith((".", "]"))
            )
        return True
    if prev_caps or TITLE_RE.match(prev) or ACTNO_RE.match(prev) or BARE_KEYWORD_RE.match(prev):
        return True
    if KEYWORD_RE.match(line):
        return prev_open or prev_caps
    if SECTION_RE.match(line):
        # also after an unpunctuated line (a group heading, "...made by rules") when the
        # line holds a complete "N. Title.—" heading; after a group heading; and always for
        # a repealed section "249. [Partner's liability ...] Rep. by ..."
        return (
            prev_terminal or prev.endswith("]") or bool(INLINE_HEADING_RE.match(line))
            or is_group_heading(prev) or bool(REPEALED_SECTION_RE.match(line))
        )
    if ITEM_RE.match(line):
        return bool(prev_open) or prev.endswith(("—", "–"))
    if prev_terminal and re.match(r"[A-Z“‘\"\[(]", line):
        return True
    return False


GROUP_HEADINGS: list[str] = []


def is_group_heading(line: str) -> bool:
    return bool(
        line and len(line) <= 100 and line[0].isupper() and not line.startswith("    ")
        and not TERMINAL_RE.search(line) and not is_caps_line(line)
        and not SECTION_RE.match(line) and not KEYWORD_RE.match(line)
    )


def assemble(lines: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Join (line, page) items into (paragraph, page where it starts)."""
    paras: list[tuple[str, int]] = []
    for line, pg in lines:
        if paras and not starts_unit(paras[-1][0], line):
            paras[-1] = (join_two(paras[-1][0], line), paras[-1][1])
        else:
            paras.append((line, pg))
    return paras


# --------------------------------------------------------------------------- cleaning


@dataclass
class Result:
    name: str
    text: str
    removed: list[tuple[str, str]]
    kept_footnotes: int
    markers: list[MarkerRemoval]


def clean(name: str, keep_sor: bool = False) -> tuple[str, Result]:
    pdf_name, title = ACTS[name]
    raw_pages, pages = read_pages(RAW / pdf_name)
    raw_text = "\f".join(raw_pages)

    full = [(l, f, p.number) for p in pages for l, f in p.lines]
    removed = [r for p in pages for r in p.removed]
    plain = [norm_ws(l) for l, _, _ in full]

    # rule 3: front matter ends where the Act's title is followed by "ACT NO."
    start = next(
        (i for i in range(len(plain) - 1)
         if TITLE_RE.match(plain[i]) and title in plain[i] and ACTNO_RE.match(plain[i + 1])),
        None,
    )
    if start is None:
        raise RuntimeError(f"{name}: title '{title}' followed by 'ACT NO.' not found")
    removed += [("front matter / table of contents", l) for l in plain[:start]]
    body_first_page = full[start][2]

    # rule 4: Statement of Objects and Reasons
    end = next((i for i in range(start, len(plain)) if SOR_RE.match(plain[i])), None)
    if end is not None and not keep_sor:
        removed += [("statement of objects and reasons", l) for l in plain[end:]]
        sor_page = full[end][2]
    else:
        end, sor_page = len(full), 10**9

    # rule 5: inline markers
    stream, markers = strip_markers(full[start:end], name)
    removed += [(f"inline marker: {m.kind}", m.removed) for m in markers]

    notes_by_page = {
        p.number: p.footnotes for p in pages if p.footnotes and body_first_page <= p.number < sor_page
    }
    for p in pages:
        if p.footnotes and not (body_first_page <= p.number < sor_page):
            removed += [("footnote outside the Act text", n) for n in p.footnotes]

    paras = assemble(stream)

    # rule 8 + footnote placement
    out: list[str] = []
    pending: list[tuple[int, list[str]]] = sorted(notes_by_page.items())

    def flush(before_page: int) -> None:
        nonlocal pending
        # one group per page (numbering restarts on every page), separated by a blank line
        for pg, ns in pending:
            if pg < before_page:
                out.append("")
                out.extend("    " + n for n in ns)
        pending = [(pg, ns) for pg, ns in pending if pg >= before_page]

    in_schedule = False
    for para, pg in paras:
        in_schedule = in_schedule or bool(SCHEDULE_RE.match(para))
        is_heading = bool(SECTION_RE.match(para) and HEADING_SPLIT_RE.match(para))
        is_block = bool(CHAPTER_RE.match(para) or SCHEDULE_RE.match(para))
        is_repealed_section = bool(REPEALED_SECTION_RE.match(para))
        if is_heading or is_block or is_repealed_section:
            # a short unpunctuated line just before a heading is a group heading
            # ("Contracts which must be performed"): it goes with the section after it
            group = None
            if is_heading and out and is_group_heading(out[-1]):
                group = out.pop()
                GROUP_HEADINGS.append(group)
            flush(pg)
            if out and out[-1] != "":
                out.append("")
            if group:
                out.append(group)
        if SECTION_RE.match(para) and not (is_heading or is_repealed_section or in_schedule):
            WARNINGS.append(f"{name}: numbered paragraph without a heading dash: {para[:90]!r}")
        if is_heading:
            m = HEADING_SPLIT_RE.match(para)
            removed.append(("heading dash", para[m.end(1) : m.start(2)].strip()))
            out.append(m.group(1))
            if m.group(2):
                out.append(m.group(2))
        else:
            out.append(para)
    flush(10**9)

    text = "\n".join(out).strip("\n") + "\n"
    n_notes = sum(len(v) for v in notes_by_page.values())
    return raw_text, Result(name, text, removed, n_notes, markers)


# --------------------------------------------------------------------------- verification


def tokens(text: str) -> list[str]:
    """Runs of letters, single digits and single punctuation marks; whitespace is ignored.

    Single digits, so that removing a superscript "1" from "18721" or "1151." can be
    checked; runs of letters, so that a changed word is caught.
    """
    return re.findall(r"[^\W\d_]+|\d|_|[^\w\s]", text)


def verify(raw_text: str, clean_text: str, removed: list[tuple[str, str]]) -> tuple[bool, list[str]]:
    """Two checks of the cleaned text against the raw extraction.

    1. Nothing added or changed: the tokens of the clean text appear in the raw
       text in the same order. Footnote lines (indented) are checked as a separate
       sequence because they are moved to the end of their section.
    2. Nothing lost: the raw tokens are exactly the clean tokens plus the tokens of
       everything in the removal report (compared as multisets).
    """
    body = "\n".join(l for l in clean_text.split("\n") if not l.startswith("    "))
    notes = "\n".join(l.strip() for l in clean_text.split("\n") if l.startswith("    "))
    raw_t = tokens(raw_text)
    problems: list[str] = []
    for label, part in (("body", body), ("footnotes", notes)):
        i = 0
        for t in tokens(part):
            while i < len(raw_t) and raw_t[i] != t:
                i += 1
            if i == len(raw_t):
                problems.append(f"order check, {label}: {t!r} not found in order in the raw text")
                break
            i += 1
    kept = Counter(tokens(clean_text))
    dropped = Counter(t for _, line in removed for t in tokens(line))
    raw_c = Counter(raw_t)
    missing = raw_c - (kept + dropped)  # in raw, but neither kept nor listed as removed
    extra = (kept + dropped) - raw_c  # kept or removed, but not in raw
    if missing:
        problems.append(f"completeness: raw text neither kept nor removed: {dict(missing.most_common(15))}")
    if extra:
        problems.append(f"completeness: text not in the raw extraction: {dict(extra.most_common(15))}")
    return not problems, problems


# --------------------------------------------------------------------------- main


def removal_report(res: Result) -> list[str]:
    lines = [f"Removal report for docs/{res.name}.txt (written by scripts/pdf_to_text.py)", ""]
    cats = Counter(c for c, _ in res.removed)
    lines.append("Summary:")
    lines += [f"  {n:5d} x {c}" for c, n in sorted(cats.items())]
    lines += ["", "Inline markers (rule 5), in document order:  page | kind | removed",
              "    before: original text, removed part in ⟦ ⟧", "    after:  cleaned text, ‸ = where it was", ""]
    for m in res.markers:
        lines += [f"p{m.page} | {m.kind} | {m.removed}", f"    before: {m.before}", f"    after:  {m.after}"]
    lines += ["", "Other removals:"]
    for c, line in res.removed:
        if not c.startswith("inline marker") and c not in ("page number", "watermark", "heading dash"):
            lines.append(f"[{c}] {line}")
    lines += ["", "Hyphen joins (line breaks repaired, hyphen kept): " + ", ".join(sorted(set(HYPHEN_JOINS)))]
    lines += ["Group headings: " + " | ".join(GROUP_HEADINGS)]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help=f"Acts to convert (default: all): {', '.join(ACTS)}")
    ap.add_argument("--keep-objects-and-reasons", action="store_true")
    ap.add_argument("--report", action="store_true", help="also print the removal reports")
    args = ap.parse_args(argv)

    unknown = [n for n in args.names if n not in ACTS]
    if unknown:
        ap.error(f"unknown Act(s): {', '.join(unknown)}")
    DOCS.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in args.names or ACTS:
        HYPHEN_JOINS.clear()
        GROUP_HEADINGS.clear()
        WARNINGS.clear()
        raw_text, res = clean(name, keep_sor=args.keep_objects_and_reasons)
        (RAW / f"{name}.raw.txt").write_text(raw_text, encoding="utf-8", newline="\n")
        (DOCS / f"{name}.txt").write_text(res.text, encoding="utf-8", newline="\n")
        report = removal_report(res)
        (RAW / f"{name}.removals.txt").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
        good, problems = verify(raw_text, res.text, res.removed)
        ok &= good
        print(f"{name}: {len(res.text):,} chars, {res.kept_footnotes} amendment footnotes kept, "
              f"{len(res.markers)} inline markers removed; checks {'OK' if good else 'FAILED'}")
        for c, n in sorted(Counter(c for c, _ in res.removed).items()):
            print(f"    removed {n:4d} x {c}")
        for p in problems + WARNINGS:
            print("    !!", p)
        if args.report:
            print("\n".join("    " + l for l in report))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
