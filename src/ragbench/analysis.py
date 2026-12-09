"""Analysis of stored runs: tables, paired comparisons and exports.

This is the data layer of the dashboard. It has no UI code, so everything the
dashboard shows can be unit-tested (tests/test_analysis.py) and reused from a
notebook or script.

A "run" here is the dict returned by store.load_run: config, meta, metrics,
per_question.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError
from .store import DEFAULT_RUNS_DIR, load_run

RUN_FILES = ("config.json", "meta.json", "metrics.json", "per_question.jsonl")

# Columns of runs_table that do not depend on the runs' k values. Metric columns
# (mrr, hit@k, recall@k, ndcg@k) sit between IDENTITY_COLUMNS and COST_COLUMNS.
IDENTITY_COLUMNS = [
    "run_id", "name", "corpus", "short_label",
    "chunker", "chunk_size", "retriever", "retriever_model", "fusion", "reranker",
]
COST_COLUMNS = ["latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "n_chunks", "index_mib", "build_seconds"]
PROVENANCE_COLUMNS = ["started_at", "config_hash", "data_hash"]
RUNS_COLUMNS = IDENTITY_COLUMNS + ["mrr"] + COST_COLUMNS + PROVENANCE_COLUMNS

_METRIC = re.compile(r"^(mrr|(hit|recall|ndcg)@(\d+))$")


# --- loading -----------------------------------------------------------------------

@dataclass(frozen=True)
class RunLoadError:
    run_id: str
    file: str
    problem: str

    def message(self) -> str:
        return f"Run {self.run_id} could not be read: {self.file} {self.problem}."


@dataclass
class RunsScan:
    runs: list[dict] = field(default_factory=list)  # newest first
    errors: list[RunLoadError] = field(default_factory=list)


def scan_runs(runs_dir: Path | str = DEFAULT_RUNS_DIR) -> RunsScan:
    """Load every run folder; a broken folder becomes an error entry instead of an exception."""
    runs_dir = Path(runs_dir)
    scan = RunsScan()
    if not runs_dir.is_dir():
        return scan
    for d in sorted((p for p in runs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")), reverse=True):
        missing = [f for f in RUN_FILES if not (d / f).is_file()]
        if missing:
            scan.errors.append(RunLoadError(d.name, missing[0], "is missing"))
            continue
        try:
            scan.runs.append(load_run(d.name, runs_dir))
        except json.JSONDecodeError as exc:
            scan.errors.append(RunLoadError(d.name, _file_of(exc, d), f"is not valid JSON ({exc.msg}, line {exc.lineno})"))
        except ConfigError as exc:
            scan.errors.append(RunLoadError(d.name, "config.json", f"is not a valid config ({exc})"))
        except (OSError, UnicodeDecodeError, KeyError, TypeError) as exc:
            scan.errors.append(RunLoadError(d.name, "a run file", f"could not be read ({exc})"))
    return scan


def _file_of(exc: json.JSONDecodeError, d: Path) -> str:
    """Name the file whose JSON failed to parse."""
    for name in RUN_FILES:
        text = (d / name).read_text(encoding="utf-8", errors="replace")
        try:
            if name.endswith(".jsonl"):
                for line in text.splitlines():
                    if line.strip():
                        json.loads(line)
            else:
                json.loads(text)
        except json.JSONDecodeError:
            return name
    return "a run file"


def runs_signature(runs_dir: Path | str) -> tuple:
    """Changes whenever a run folder or run file is added, removed or rewritten (for caching)."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return ()
    sig = [runs_dir.stat().st_mtime_ns]
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            for f in RUN_FILES:
                p = d / f
                sig.append((d.name, f, p.stat().st_mtime_ns if p.exists() else 0))
    return tuple(sig)


# --- describing a run -----------------------------------------------------------------

def _model_short(name: str) -> str:
    return name.rstrip("/").split("/")[-1]


def describe(run: dict) -> dict:
    """Pipeline settings of a run, flattened for tables."""
    cfg = run["config"]
    ch, rt, rr = cfg.chunker, cfg.retriever, cfg.reranker
    size = ch.size if ch.type == "fixed" else ch.max_size
    model = rt.model if rt.type == "dense" else rt.dense.model if rt.type == "hybrid" else ""
    fusion = rt.fusion if rt.type == "hybrid" else ""
    return {
        "chunker": ch.type,
        "chunk_size": size,
        "retriever": rt.type,
        "retriever_model": model,
        "fusion": fusion,
        "reranker": rr.model if rr is not None else "none",
    }


def short_label(run: dict) -> str:
    """A few words describing the pipeline, e.g. "section-1000 · hybrid rrf · rerank"."""
    d = describe(run)
    parts = [f"{d['chunker']}-{d['chunk_size']}"]
    if d["retriever"] == "bm25":
        parts.append("bm25")
    elif d["retriever"] == "dense":
        parts.append(f"dense {_model_short(d['retriever_model'])}")
    else:
        parts.append(f"hybrid {d['fusion']}")
    if d["reranker"] != "none":
        parts.append("rerank")
    return " · ".join(parts)


def metric_sort_key(name: str) -> tuple:
    m = _METRIC.match(name)
    if not m:
        return (9, 0, name)
    if m.group(1) == "mrr":
        return (0, 0, "")
    return ({"hit": 1, "recall": 2, "ndcg": 3}[m.group(2)], int(m.group(3)), "")


def metric_names(metrics: dict) -> list[str]:
    """Metric keys of a metrics dict (mrr, hit@k, recall@k, ndcg@k), in a stable order."""
    return sorted((k for k in metrics if _METRIC.match(k)), key=metric_sort_key)


# --- tables ------------------------------------------------------------------------

def runs_row(run: dict) -> dict:
    meta, metrics = run["meta"], run["metrics"]
    overall = metrics["overall"]
    lat = metrics.get("latency_ms", {})
    row = {
        "run_id": meta["run_id"],
        "name": meta.get("name", run["config"].name),
        "corpus": meta.get("corpus_name", ""),
        "short_label": short_label(run),
        **describe(run),
    }
    row.update({k: overall[k] for k in metric_names(overall)})
    row.update({
        "latency_mean_ms": lat.get("mean"),
        "latency_p50_ms": lat.get("p50"),
        "latency_p95_ms": lat.get("p95"),
        "n_chunks": metrics["index"]["n_chunks"],
        "index_mib": metrics["index"]["index_bytes"] / (1024 * 1024),
        "build_seconds": metrics.get("build_seconds"),
        "started_at": meta.get("started_at", ""),
        "config_hash": meta.get("config_hash", ""),
        "data_hash": meta.get("data_hash", ""),
    })
    return row


def runs_frame(runs: list[dict]) -> pd.DataFrame:
    """One row per run, with the columns of runs_table."""
    if not runs:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in RUNS_COLUMNS})
    rows = [runs_row(r) for r in runs]
    metric_cols = sorted({k for r in rows for k in r if _METRIC.match(k)}, key=metric_sort_key)
    cols = IDENTITY_COLUMNS + metric_cols + COST_COLUMNS + PROVENANCE_COLUMNS
    return pd.DataFrame(rows).reindex(columns=cols)


def runs_table(runs_dir: Path | str = DEFAULT_RUNS_DIR) -> pd.DataFrame:
    """One row per complete run in runs_dir, newest first. Empty (with the columns) if none."""
    return runs_frame(scan_runs(runs_dir).runs)


def first_relevant_rank(row: dict) -> int | None:
    for r in row["retrieved"]:
        if r["gold_hits"]:
            return int(r["rank"])
    return None


def per_question_table(run: dict) -> pd.DataFrame:
    rows = []
    for q in run["per_question"]:
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            **{k: q["metrics"][k] for k in metric_names(q["metrics"])},
            "first_relevant_rank": first_relevant_rank(q),
            "latency_ms": q.get("latency_ms"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["first_relevant_rank"] = df["first_relevant_rank"].astype("Int64")
    return df


def by_type_table(runs: list[dict]) -> pd.DataFrame:
    """Mean metrics per question type per run (long format: one row per run and type)."""
    rows = []
    for run in runs:
        for qtype, m in run["metrics"].get("by_type", {}).items():
            rows.append({
                "run_id": run["meta"]["run_id"],
                "short_label": short_label(run),
                "type": qtype,
                "n": m["n"],
                **{k: m[k] for k in metric_names(m)},
            })
    return pd.DataFrame(rows)


# --- paired comparison ---------------------------------------------------------------

class DataMismatch(ValueError):
    """Two runs were made on different corpus data and cannot be compared question by question."""


@dataclass(frozen=True)
class Comparison:
    metric: str
    run_a: str
    run_b: str
    n_questions: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    b_better: int
    a_better: int
    tied: int
    verdict: str

    def as_dict(self) -> dict:
        return asdict(self)


def paired_bootstrap(diffs, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of the paired differences and a percentile-bootstrap 95% CI of that mean.

    Questions are resampled with replacement (numpy default_rng(seed)), so the
    interval is reproducible.
    """
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        raise ValueError("no questions to compare")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def verdict(ci_low: float, ci_high: float) -> str:
    if ci_low > 0:
        return "B is better"
    if ci_high < 0:
        return "A is better"
    return "no clear difference"


def _paired_values(run_a: dict, run_b: dict, metric: str) -> pd.DataFrame:
    ha, hb = run_a["meta"].get("data_hash"), run_b["meta"].get("data_hash")
    if ha != hb:
        raise DataMismatch(
            f"Runs {run_a['meta']['run_id']} and {run_b['meta']['run_id']} were made on different "
            f"corpus data (data hash {ha} vs {hb}); questions cannot be compared one to one."
        )
    a = {q["id"]: q for q in run_a["per_question"]}
    b = {q["id"]: q for q in run_b["per_question"]}
    if set(a) != set(b):
        raise DataMismatch("the two runs do not have the same question ids")
    for name, run in (("A", run_a), ("B", run_b)):
        if run["per_question"] and metric not in run["per_question"][0]["metrics"]:
            raise ValueError(f"run {name} ({run['meta']['run_id']}) has no metric '{metric}'")
    rows = [
        {"id": qid, "type": a[qid]["type"], "question": a[qid]["question"],
         "a": float(a[qid]["metrics"][metric]), "b": float(b[qid]["metrics"][metric])}
        for qid in a  # question-file order
    ]
    df = pd.DataFrame(rows)
    df["diff"] = df["b"] - df["a"]
    return df


def compare_runs(run_a: dict, run_b: dict, metric: str, n_boot: int = 10000, seed: int = 0) -> Comparison:
    """Paired comparison of two runs on the same corpus data; B - A, A is the baseline."""
    df = _paired_values(run_a, run_b, metric)
    mean, lo, hi = paired_bootstrap(df["diff"].to_numpy(), n_boot=n_boot, seed=seed)
    eps = 1e-12
    return Comparison(
        metric=metric,
        run_a=run_a["meta"]["run_id"],
        run_b=run_b["meta"]["run_id"],
        n_questions=len(df),
        mean_a=float(df["a"].mean()),
        mean_b=float(df["b"].mean()),
        mean_diff=mean,
        ci_low=lo,
        ci_high=hi,
        b_better=int((df["diff"] > eps).sum()),
        a_better=int((df["diff"] < -eps).sum()),
        tied=int((df["diff"].abs() <= eps).sum()),
        verdict=verdict(lo, hi),
    )


def question_diff(run_a: dict, run_b: dict, metric: str) -> pd.DataFrame:
    """Per question: A, B and B - A, sorted by B - A (largest losses for B first)."""
    df = _paired_values(run_a, run_b, metric)
    return df.sort_values(["diff", "id"], kind="stable").reset_index(drop=True)


# --- exports (bytes, ready for a download button) --------------------------------------

def runs_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def per_question_csv(run: dict) -> bytes:
    return per_question_table(run).to_csv(index=False).encode("utf-8")


def run_json(run: dict) -> bytes:
    """Config, meta, metrics and per-question results of one run, in one JSON file."""
    data = {
        "config": run["config"].model_dump(mode="json"),
        "meta": run["meta"],
        "metrics": run["metrics"],
        "per_question": run["per_question"],
    }
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


HEADLINE = ["mrr", "hit@1", "recall@5", "recall@10", "ndcg@10"]


def comparison_markdown(runs: list[dict]) -> bytes:
    """A Markdown table of the runs' headline metrics, for the written study."""
    head = ["Pipeline", "Run", "MRR", "hit@1", "recall@5", "recall@10", "nDCG@10", "Latency (ms)", "Index (MiB)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---"] + ["---:"] * 7) + "|"]
    for run in runs:
        r = runs_row(run)
        cells = [r["short_label"], r["run_id"]]
        cells += [f"{r[m]:.3f}" if m in r and r[m] is not None else "–" for m in HEADLINE]
        cells += [f"{r['latency_mean_ms']:.2f}" if r["latency_mean_ms"] is not None else "–", f"{r['index_mib']:.2f}"]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    corpora = sorted({run["meta"].get("corpus_name", "") for run in runs})
    note = (
        f"\nCorpus: {', '.join(corpora)}. Metrics are means over questions; "
        "latency is the mean search time per question.\n"
    )
    return ("\n".join(lines) + "\n" + note).encode("utf-8")
