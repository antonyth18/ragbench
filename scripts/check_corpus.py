#!/usr/bin/env python3
"""Checks on the cleaned Acts in corpora/indian_acts/docs/ (run after scripts/pdf_to_text.py).

    python scripts/check_corpus.py            # summary of every check
    python scripts/check_corpus.py --lines    # also print the first 40 / middle 40 lines

For each Act:
  1. size and section headings: characters, number of section headings, first and
     last section number, compared with the PDF's own ARRANGEMENT OF SECTIONS
     (missing / extra / duplicate headings, gaps in the numbering, order);
  2. noise: lines that are only digits, lines repeated more than 5 times, "Page" /
     "indiacode" fragments, and inline markers left over ("1[", "*", digits glued
     to words, unbalanced brackets);
  3. 10 random sentences (fixed seed) looked up in the raw extraction, ignoring
     whitespace. A sentence from which an inline marker was removed is looked up
     again allowing a marker ("1[", "]", "2***", a 1-2 digit superscript) in
     between, and reported as such.

Exit status 1 if a check fails. Needs only the standard library.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpora" / "indian_acts"
NAMES = ["rti_act_2005", "consumer_protection_2019", "it_act_2000", "contract_act_1872"]
HEADING = re.compile(r"^\[?(\d+)([A-Z]{0,2})\.\s?\S")
SCHEDULE = re.compile(r"^\[?(?:THE\s+\w+\s+)?SCHEDULE\b")
# what may sit between two characters of a sentence in the raw text when a marker was removed
MARKER_GAP = r"(?:\s|\d{1,2}\[|\]|\d{0,2}(?:\s*\*)+|\d{1,2})*?"


def key(num: tuple[str, str]) -> tuple[int, str]:
    return int(num[0]), num[1]


def fmt(nums) -> str:
    return ", ".join(n + s for n, s in nums) or "none"


def toc_numbers(raw: str) -> list[tuple[str, str]]:
    """Section numbers listed in the PDF's ARRANGEMENT OF SECTIONS."""
    start = raw.index("ARRANGEMENT OF SECTIONS")
    end = re.search(r"\nACT NO\. \d+ OF \d+", raw[start:]).start() + start
    nums = []
    for line in raw[start:end].split("\n"):
        m = re.match(r"^\s*\[?(\d+)([A-Z]{0,2})\.\s*\S", line)
        if m:
            nums.append((m.group(1), m.group(2)))
    return nums


def body_headings(lines: list[str]) -> list[tuple[str, str]]:
    """Section headings: a numbered line after a blank line (or after a group heading)."""
    out = []
    for i, line in enumerate(lines):
        if SCHEDULE.match(line):
            break  # schedule items ("1. Intelligence Bureau.") are not sections
        m = HEADING.match(line)
        after_blank = i == 0 or lines[i - 1] == ""
        after_group = i >= 2 and lines[i - 2] == "" and not HEADING.match(lines[i - 1])
        if m and (after_blank or after_group):
            out.append((m.group(1), m.group(2)))
    return out


def gaps(nums) -> list[int]:
    ints = sorted({int(n) for n, _ in nums})
    return [i for i in range(ints[0], ints[-1] + 1) if i not in set(ints)]


def bracket_balance(lines: list[str]) -> list[str]:
    depth, problems = 0, []
    for n, line in enumerate(lines, 1):
        if line.startswith("    "):
            continue  # footnotes
        for c in line:
            depth += (c == "[") - (c == "]")
            if depth < 0:
                problems.append(f"line {n}: ']' without '['")
                depth = 0
    if depth:
        problems.append(f"{depth} '[' never closed")
    return problems


def check(name: str, show_lines: bool) -> bool:
    text = (CORPUS / "docs" / f"{name}.txt").read_text(encoding="utf-8")
    raw = (CORPUS / "raw" / f"{name}.raw.txt").read_text(encoding="utf-8")
    lines = text.split("\n")
    ok = True
    print("=" * 100)
    print(name)
    print("=" * 100)

    # 1. size and headings
    heads = body_headings(lines)
    toc = toc_numbers(raw)
    missing = sorted(set(toc) - set(heads), key=key)
    extra = sorted(set(heads) - set(toc), key=key)
    dup = [h for h, c in Counter(heads).items() if c > 1]
    in_order = [key(h) for h in heads] == sorted(key(h) for h in heads)
    print(f"characters: {len(text):,}   lines: {len(lines):,}")
    print(f"section headings: {len(heads)}   first: {fmt(heads[:1])}   last: {fmt(heads[-1:])}   "
          f"in the PDF's arrangement of sections: {len(toc)}")
    print(f"  missing: {fmt(missing)}   extra: {fmt(extra)}   duplicates: {fmt(dup)}   "
          f"gaps in numbering: {gaps(heads) or 'none'}   in order: {in_order}")
    ok &= not (missing or extra or dup) and in_order

    # 2. noise and leftover markers
    body = [(n, l) for n, l in enumerate(lines, 1) if not l.startswith("    ")]
    only_digits = [n for n, l in body if re.fullmatch(r"\s*\d+\s*", l)]
    reps = [(l, c) for l, c in Counter(l for _, l in body if l.strip()).items() if c > 5]
    frag = [(n, l) for n, l in body if re.search(r"\bpage\b|indiacode|india code", l, re.I)]
    leftovers = {
        "'N[' marks": [n for n, l in body if re.search(r"\d\[", l)],
        "asterisks": [n for n, l in body if "*" in l],
        "digits glued to a word ('date1')": [n for n, l in body if re.search(r"[a-z]\d", l)],
        "digit after a full stop ('received.4')": [n for n, l in body if re.search(r"[a-z]\.\d{1,2}\b(?![.\d])", l)],
    }
    print(f"noise: digit-only lines: {only_digits or 'none'}   'Page'/'indiacode' fragments: "
          f"{[n for n, _ in frag] or 'none'}")
    print(f"noise: lines repeated > 5 times: {reps or 'none'}")
    for label, found in leftovers.items():
        print(f"markers left: {label}: {found or 'none'}")
        for n in found[:5]:
            print(f"    line {n}: {lines[n - 1][:120]}")
    balance = bracket_balance(lines)
    print(f"markers left: bracket balance: {balance or 'OK'}")
    ok &= not (only_digits or frag)

    # 3. random sentences
    rng = random.Random(f"ragbench-{name}")
    raw_n = re.sub(r"\s+", "", raw)
    sentences = [
        s for l in lines if l.strip()
        for s in re.split(r"(?<=[.;:])\s+(?=[A-Z(“])", l.strip()) if len(s.split()) >= 6
    ]
    print("10 random sentences, looked up in the raw extraction ignoring whitespace:")
    for s in rng.sample(sentences, 10):
        flat = re.sub(r"\s+", "", s)
        if flat in raw_n:
            status = "FOUND"
        elif re.search(MARKER_GAP.join(re.escape(c) for c in flat), raw):
            status = "FOUND, with inline markers in the raw text"
        else:
            status = "NOT FOUND"
            ok = False
        print(f"  [{status}] {s[:110]}{'...' if len(s) > 110 else ''}")

    if show_lines:
        print("--- first 40 lines")
        for l in lines[:40]:
            print("  |" + l)
        mid = len(lines) // 2
        print(f"--- 40 lines from the middle (lines {mid + 1}-{mid + 40})")
        for l in lines[mid : mid + 40]:
            print("  |" + l)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lines", action="store_true", help="print the first and middle 40 lines")
    args = ap.parse_args()
    results = {name: check(name, args.lines) for name in NAMES}
    print("=" * 100)
    for name, good in results.items():
        print(f"{name}: {'all checks passed' if good else 'CHECK FAILED'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
