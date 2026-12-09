"""Shared helpers for the dashboard pages: settings, cached loading, labels, highlighting.

Pages only arrange what ragbench.analysis computes; nothing here computes a metric.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import streamlit as st

from ragbench.analysis import RunsScan, runs_signature, scan_runs, short_label


@dataclass(frozen=True)
class Settings:
    root: Path  # project folder holding corpora/ and configs/
    runs_dir: Path
    cache_dir: Path

    @property
    def corpora_dir(self) -> Path:
        return self.root / "corpora"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"


def settings() -> Settings:
    """From `streamlit run app.py -- --runs-dir X --cache-dir Y`, else the environment, else defaults."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root")
    parser.add_argument("--runs-dir")
    parser.add_argument("--cache-dir")
    args, _ = parser.parse_known_args(sys.argv[1:])
    root = Path(args.root or os.environ.get("RAGBENCH_ROOT") or Path.cwd())
    runs = Path(args.runs_dir or os.environ.get("RAGBENCH_RUNS_DIR") or root / "runs")
    cache = Path(args.cache_dir or os.environ.get("RAGBENCH_CACHE_DIR") or root / "cache")
    return Settings(root=root, runs_dir=runs, cache_dir=cache)


@st.cache_data(show_spinner=False, max_entries=8)
def _scan(runs_dir: str, signature: tuple) -> RunsScan:
    return scan_runs(runs_dir)


def load_runs() -> RunsScan:
    """All runs, re-read whenever a run folder or file changes (no restart needed)."""
    runs_dir = settings().runs_dir
    return _scan(str(runs_dir), runs_signature(runs_dir))


def show_load_errors(scan: RunsScan) -> None:
    for err in scan.errors:
        st.error(err.message() + " The other runs are shown as usual.")


def run_labels(runs: list[dict]) -> dict[str, str]:
    """run_id -> a label that is unique among `runs`: the short label, plus the run time if needed."""
    labels = {r["meta"]["run_id"]: short_label(r) for r in runs}
    counts: dict[str, int] = {}
    for lab in labels.values():
        counts[lab] = counts.get(lab, 0) + 1
    return {rid: (lab if counts[lab] == 1 else f"{lab} ({rid[:15]})") for rid, lab in labels.items()}


def run_option(run: dict) -> str:
    return f"{run['meta']['run_id']} · {short_label(run)}"


def today() -> str:
    return date.today().isoformat()


def open_run_buttons(run_id: str, key: str) -> None:
    """Buttons that open a run on the Compare or Questions page."""
    c1, c2 = st.columns(2)
    if c1.button("Open in Questions", key=f"{key}-q"):
        st.session_state["questions_run"] = run_id
        st.switch_page("pages/questions.py")
    if c2.button("Select for Compare", key=f"{key}-c"):
        sel = list(st.session_state.get("selected_runs", []))
        if run_id not in sel:
            sel.append(run_id)
        st.session_state["selected_runs"] = sel
        st.switch_page("pages/compare.py")


def highlight_html(text: str, chunk_start: int, chunk_end: int, doc_id: str, gold: list[dict]) -> str:
    """The chunk text as HTML, with characters inside a gold span of the same document marked.

    Uses the stored spans only. The chunk's span text is the end of its indexed text
    (the section chunker may put the heading in front), so span offsets are shifted
    by the length of that prefix.
    """
    prefix = max(0, len(text) - (chunk_end - chunk_start))
    marks = [False] * len(text)
    for g in gold:
        if g["doc_id"] != doc_id:
            continue
        lo, hi = max(chunk_start, g["start"]), min(chunk_end, g["end"])
        for i in range(lo, hi):
            pos = prefix + (i - chunk_start)
            if 0 <= pos < len(text):
                marks[pos] = True
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and marks[j] == marks[i]:
            j += 1
        piece = html.escape(text[i:j])
        out.append(f"<mark>{piece}</mark>" if marks[i] else piece)
        i = j
    body = "".join(out)
    return (
        "<div style='white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 0.85rem; "
        "border: 1px solid rgba(128,128,128,0.4); border-radius: 4px; padding: 0.5rem;'>"
        f"{body}</div>"
    )


# --- corpora ---------------------------------------------------------------------------------

def find_corpora(corpora_dir: Path) -> list[Path]:
    """Folders under corpora_dir that have docs/ and questions.jsonl."""
    if not corpora_dir.is_dir():
        return []
    return sorted(p for p in corpora_dir.iterdir() if (p / "docs").is_dir() and (p / "questions.jsonl").is_file())


def _corpus_signature(path: Path) -> tuple:
    files = [path / "corpus.yaml", path / "questions.jsonl", *sorted((path / "docs").glob("*.txt"))]
    return tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files if f.exists())


@st.cache_data(show_spinner=False, max_entries=32)
def _corpus_status(path: str, signature: tuple) -> dict:
    from collections import Counter

    from ragbench.corpus import CorpusError, load_corpus

    try:
        c = load_corpus(path)
    except CorpusError as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "name": c.name,
        "documents": len(c.documents),
        "questions": len(c.questions),
        "types": dict(sorted(Counter(q.qtype for q in c.questions).items())),
        "data_hash": c.data_hash,
    }


def corpus_status(path: Path) -> dict:
    """load_corpus result as counts, or the validation errors; re-checked when a corpus file changes."""
    return _corpus_status(str(path), _corpus_signature(path))
