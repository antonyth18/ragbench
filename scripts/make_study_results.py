#!/usr/bin/env python3
"""Regenerate the study's tables and figures from stored runs (no hand-entered numbers).

    python scripts/make_study_results.py                       # from runs/
    python scripts/make_study_results.py --runs-dir study/runs # from the shipped copies
    python scripts/make_study_results.py --copy-runs           # also copy the study runs to study/runs/

Writes:
    study/results.md        all study runs: quality, latency, index size, build time; per question type
    study/comparisons.md    paired comparisons (MRR and recall@5) between the planned pairs of configs
    study/figures/*.png     recall@k curves, MRR with bootstrap CIs, MRR vs latency, MRR per question type

A study run is a run whose stored config hash equals the hash of a config file in
configs/study/. If a config was run several times, the newest run is used.
"""

from __future__ import annotations

import argparse
from collections import Counter
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ragbench.analysis import (
    by_type_table,
    compare_runs,
    paired_bootstrap,
    runs_frame,
    scan_runs,
    short_label,
)
from ragbench.chunking import chunk_documents
from ragbench.corpus import load_corpus
from ragbench.verify_all import study_configs

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, SEED = 10000, 0

PAIRS = [
    ("s01", "s02", "Chunking, BM25: fixed 512 → fixed 1000"),
    ("s01", "s03", "Chunking, BM25: fixed 512 → sentence 800"),
    ("s01", "s04", "Chunking, BM25: fixed 512 → section 1000"),
    ("s04", "s05", "Retriever, section 1000: BM25 → dense MiniLM"),
    ("s05", "s06", "Retriever, section 1000: dense MiniLM → dense BGE-small"),
    ("s04", "s07", "Retriever, section 1000: BM25 → hybrid RRF"),
    ("s05", "s07", "Retriever, section 1000: dense MiniLM → hybrid RRF"),
    ("s07", "s08", "Fusion, section 1000: RRF → weighted (0.5)"),
    ("s05", "s09", "Chunking, dense MiniLM: section 1000 → fixed 512"),
    ("s05", "s10", "Chunking, dense MiniLM: section 1000 → sentence 800"),
    ("s04", "s11", "Reranking: BM25 → BM25 + cross-encoder"),
    ("s07", "s12", "Reranking: hybrid RRF → hybrid RRF + cross-encoder"),
]
SENSITIVITY = [
    ("s07", "s13", "Relevance-rule sensitivity: min_overlap 0.5 → 0.3"),
    ("s07", "s14", "Relevance-rule sensitivity: min_overlap 0.5 → 0.7"),
]
METRICS = ["mrr", "recall@5"]

# Figures. Categorical colours in a fixed order (validated for colour-vision deficiency);
# a run keeps its colour in every panel it appears in.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FIXED_COLOURS = {"s04": PALETTE[0], "s05": PALETTE[1], "s07": PALETTE[2]}
RECALL_PANELS = [
    ("Chunking, BM25", ["s04", "s01", "s02", "s03"]),
    ("Chunking, dense MiniLM", ["s05", "s09", "s10"]),
    ("Retrievers, section 1000", ["s04", "s05", "s06", "s07", "s08"]),
    ("Reranking, section 1000", ["s04", "s11", "s07", "s12"]),
]
SCATTER_LABEL_OFFSETS = {"s05": (-38, 14), "s07": (-30, 26), "s08": (22, 18), "s10": (10, -18), "s11": (-20, -22)}


def load_study(runs_dir: Path, study_dir: Path) -> dict[str, dict]:
    """sNN -> newest run of that study config."""
    by_hash = study_configs(study_dir)
    scan = scan_runs(runs_dir)
    for err in scan.errors:
        print(f"warning: {err.message()}", file=sys.stderr)
    study: dict[str, dict] = {}
    for run in scan.runs:  # newest first
        path = by_hash.get(run["meta"].get("config_hash"))
        if path is None:
            continue
        sid = Path(path).stem.split("_")[0]
        study.setdefault(sid, run | {"study_file": Path(path).name})
    return dict(sorted(study.items()))


def fmt(x, digits=3) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def label(sid: str, run: dict) -> str:
    rule = run["config"].relevance.min_overlap
    return f"{short_label(run)}" + (f" · overlap {rule}" if rule != 0.5 else "")


def corpus_section(meta: dict) -> list[str]:
    """Documents and questions of the study corpus, read from the corpus folder the runs used."""
    path = ROOT / meta["corpus_path"]
    corpus = load_corpus(path)
    if corpus.data_hash != meta.get("data_hash"):
        raise SystemExit(
            f"{path} has data hash {corpus.data_hash}, but the runs used {meta.get('data_hash')}; "
            "the corpus changed after the study was run"
        )
    gold_docs = {d: 0 for d in corpus.documents}
    for q in corpus.questions:
        for d in {g.doc_id for g in q.gold}:
            gold_docs[d] += 1
    lines = [
        "## Corpus",
        "",
        "| Document | Characters | Words | Questions with a gold passage in it |",
        "|---|---:|---:|---:|",
    ]
    for d, doc in corpus.documents.items():
        lines.append(f"| {d} | {len(doc.text):,} | {len(doc.text.split()):,} | {gold_docs[d]} |")
    total = sum(len(doc.text) for doc in corpus.documents.values())
    words = sum(len(doc.text.split()) for doc in corpus.documents.values())
    lines.append(f"| all {len(corpus.documents)} documents | {total:,} | {words:,} | |")
    types = Counter(q.qtype for q in corpus.questions)
    n_gold = Counter(len(q.gold) for q in corpus.questions)
    lines += [
        "",
        "| Question type | Questions |",
        "|---|---:|",
        *[f"| {t} | {n} |" for t, n in sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))],
        f"| all | {len(corpus.questions)} |",
        "",
        "Gold passages per question: "
        + ", ".join(f"{n} question{'s' if c != 1 else ''} with {k}" for k, c in sorted(n_gold.items()) for n in [c])
        + f"; {sum(len(q.gold) for q in corpus.questions)} gold passages in all.",
        "",
    ]
    return lines


def _model_inputs(cfg) -> list[tuple[str, str, str]]:
    """(role, model, text prefix) for every model in a run config that reads chunk text."""
    out = []
    r = cfg.retriever
    dense = r if r.type == "dense" else getattr(r, "dense", None)
    if dense is not None:
        out.append(("embedding", dense.model, dense.doc_prefix))
    if cfg.reranker is not None:
        out.append(("reranker", cfg.reranker.model, ""))
    return out


def truncation_section(study: dict[str, dict]) -> list[str]:
    """Chunks longer than each model's input limit, counted with the model's own tokenizer.

    The limit counts the tokenizer's special tokens. For the reranker the question also
    takes room in the same input, so these counts are a lower bound for it.
    """
    from sentence_transformers import CrossEncoder, SentenceTransformer

    meta = next(iter(study.values()))["meta"]
    corpus = load_corpus(ROOT / meta["corpus_path"])
    seen: dict[tuple, tuple[int, int, int]] = {}
    rows = []
    for sid, run in study.items():
        cfg = run["config"]
        for role, model, prefix in _model_inputs(cfg):
            key = (cfg.chunker, model, prefix)
            if key not in seen:
                if role == "embedding":
                    m = SentenceTransformer(model, device="cpu")
                    tok, limit = m.tokenizer, int(m.max_seq_length)
                else:
                    m = CrossEncoder(model, device="cpu")
                    tok, limit = m.tokenizer, int(m.max_length or tok.model_max_length)
                chunks = chunk_documents(corpus.documents, cfg.chunker)
                n_tokens = [len(ids) for ids in tok([prefix + c.text for c in chunks])["input_ids"]]
                seen[key] = (sum(n > limit for n in n_tokens), len(chunks), limit)
            over, total, limit = seen[key]
            rows.append(f"| {sid} | {label(sid, run)} | {role} | {model} | {limit} | {over} of {total} ({100 * over / total:.1f}%) |")
    return [
        "",
        "## Chunks longer than a model's input limit",
        "",
        "Counted with each model's own tokenizer (special tokens included). A model reads only the first "
        "`limit` tokens of a longer chunk. For the reranker the question shares the same input, so the "
        "count is a lower bound.",
        "",
        "| Config | Pipeline | Model role | Model | Limit (tokens) | Chunks over the limit |",
        "|---|---|---|---|---:|---|",
        *rows,
    ]


def _settings(d: dict, prefix: str = "") -> str:
    """A config section as 'key=value' pairs, type first; nested sections are flattened."""
    items = sorted(d.items(), key=lambda kv: (kv[0] != "type", kv[0]))
    parts = []
    for k, v in items:
        if isinstance(v, dict):
            parts.append(_settings(v, prefix=f"{prefix}{k}."))
        else:
            parts.append(f"{prefix}{k}={'\'' + v + '\'' if isinstance(v, str) and (' ' in v or not v) else v}")
    return ", ".join(parts)


def results_md(study: dict[str, dict], missing: list[str]) -> str:
    runs = list(study.values())
    df = runs_frame(runs)
    df.index = list(study)
    corpus = runs[0]["meta"]
    lines = [
        "# Study results",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by scripts/make_study_results.py "
        "from the stored runs; no number in this file was typed by hand.",
        "",
        f"Corpus: {corpus.get('corpus_name')} (data hash {corpus.get('data_hash')}), "
        f"{runs[0]['metrics']['overall']['n_questions']} questions. Metrics are means over questions. "
        "Latency is the search time per question on the CPU (mean and 95th percentile, ms); "
        "build time covers chunking, model loading and indexing (embeddings were computed, not read "
        "from the cache, unless the run's meta.json says otherwise).",
        "",
    ]
    if missing:
        lines += [f"**Missing runs:** {', '.join(missing)} (no stored run matches these configs).", ""]
    lines += corpus_section(corpus)
    lines += [
        "## All runs",
        "",
        "| Config | Pipeline | MRR | hit@1 | recall@5 | recall@10 | nDCG@10 | Latency mean (ms) | Latency p95 (ms) | Chunks | Index (MiB) | Build (s) | Cache | Run |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for sid, run in study.items():
        r = df.loc[sid]
        cache = ", ".join(f"{k} {v}" for k, v in run["meta"].get("cache", {}).items()) or "–"
        lines.append(
            f"| {sid} | {label(sid, run)} | {fmt(r['mrr'])} | {fmt(r['hit@1'])} | {fmt(r['recall@5'])} | "
            f"{fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} | {fmt(r['latency_mean_ms'], 2)} | "
            f"{fmt(r['latency_p95_ms'], 2)} | {int(r['n_chunks'])} | {fmt(r['index_mib'], 2)} | {fmt(r['build_seconds'], 1)} | {cache} | "
            f"{r['run_id']} |"
        )
    bt = by_type_table(runs)
    bt["sid"] = bt["run_id"].map({run["meta"]["run_id"]: sid for sid, run in study.items()})
    n_per_type = bt.groupby("type")["n"].first()
    types = list(n_per_type.index)
    for metric in ("mrr", "recall@5"):
        lines += [
            "",
            f"## {metric} by question type",
            "",
            "| Config | Pipeline | " + " | ".join(f"{t} (n={n_per_type[t]})" for t in types) + " |",
            "|---|---|" + "---:|" * len(types),
        ]
        for sid, run in study.items():
            row = bt[bt["sid"] == sid].set_index("type")
            cells = [fmt(row.loc[t, metric]) if t in row.index else "–" for t in types]
            lines.append(f"| {sid} | {label(sid, run)} | " + " | ".join(cells) + " |")
    lines += truncation_section(study)
    lines += [
        "",
        "## Configs",
        "",
        "Every setting of every run, read from the run's stored config (defaults included).",
        "",
        "| Config | File | Chunker | Retriever | Reranker | Relevance | Run id |",
        "|---|---|---|---|---|---|---|",
    ]
    for sid, run in study.items():
        cfg = run["config"]
        rr = _settings(cfg.reranker.model_dump()) if cfg.reranker is not None else "none"
        lines.append(
            f"| {sid} | configs/study/{run['study_file']} | {_settings(cfg.chunker.model_dump())} | "
            f"{_settings(cfg.retriever.model_dump())} | {rr} | {_settings(cfg.relevance.model_dump())} | "
            f"{run['meta']['run_id']} |"
        )
    return "\n".join(lines) + "\n"


def comparisons_md(study: dict[str, dict]) -> str:
    lines = [
        "# Paired comparisons",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by scripts/make_study_results.py.",
        "",
        "Each row compares run B with run A (the baseline) question by question on the same "
        f"{next(iter(study.values()))['metrics']['overall']['n_questions']} questions. "
        f"The 95% confidence interval of the mean difference B − A comes from a paired bootstrap over "
        f"questions ({N_BOOT:,} resamples, seed {SEED}). The verdict is \"B is better\" or \"A is better\" "
        "only when the interval excludes 0; otherwise \"no clear difference\". Better / worse / tie count "
        "questions where B scored higher than, lower than, or the same as A.",
        "",
    ]

    def section(title: str, pairs, note: str | None = None) -> None:
        lines.extend([f"## {title}", ""])
        if note:
            lines.extend([note, ""])
        lines.extend([
            "| Comparison | A | B | Metric | A mean | B mean | B − A | 95% CI | B better / A better / tie | Verdict |",
            "|---|---|---|---|---:|---:|---:|---|---|---|",
        ])
        for a, b, what in pairs:
            if a not in study or b not in study:
                lines.append(f"| {what} | {a} | {b} | – | – | – | – | – | – | run missing |")
                continue
            for metric in METRICS:
                c = compare_runs(study[a], study[b], metric, n_boot=N_BOOT, seed=SEED)
                lines.append(
                    f"| {what} | {a} | {b} | {metric} | {c.mean_a:.3f} | {c.mean_b:.3f} | {c.mean_diff:+.3f} | "
                    f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}] | {c.b_better} / {c.a_better} / {c.tied} | {c.verdict} |"
                )
        lines.append("")

    section("Planned comparisons", PAIRS)
    section(
        "Relevance-rule sensitivity",
        SENSITIVITY,
        "s13 and s14 use the same pipeline as s07; only the relevance rule (min_overlap) differs, so "
        "these rows show how much the scores depend on the rule rather than on retrieval.",
    )
    return "\n".join(lines)


def figures(study: dict[str, dict], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    runs = list(study.values())
    df = runs_frame(runs)
    df.index = list(study)
    names = {sid: f"{sid} {label(sid, run)}" for sid, run in study.items()}
    written = []

    # 1. recall@k curves: one panel per study question, so no panel needs more than five colours
    ks = sorted(int(c.split("@")[1]) for c in df.columns if c.startswith("recall@"))
    panels = [(title, [sid for sid in sids if sid in study]) for title, sids in RECALL_PANELS]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (title, sids) in zip(axes.flat, panels):
        colours = _panel_colours(sids)
        ends = []
        for sid in sids:
            ys = [df.loc[sid, f"recall@{k}"] for k in ks]
            rerank = study[sid]["config"].reranker is not None
            ax.plot(ks, ys, marker="o", markersize=5, linewidth=2, color=colours[sid],
                    linestyle="--" if rerank else "-", label=names[sid])
            ends.append([ys[-1], sid])
        for y_text, sid in _spread(ends, gap=0.04):
            ax.annotate(sid, (ks[-1], df.loc[sid, f"recall@{ks[-1]}"]), xytext=(ks[-1] + 0.4, y_text),
                        textcoords="data", fontsize=8, va="center", color="#333333")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower right", frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("k (number of retrieved chunks considered)")
    for ax in axes[:, 0]:
        ax.set_ylabel("recall@k (share of gold passages found)")
    axes[0, 0].set(ylim=(0, 1), xticks=ks, xlim=(ks[0] - 0.5, ks[-1] + 1.6))
    fig.suptitle("recall@k by k (higher is better). Dashed: with cross-encoder reranking.\n"
                 "s13 and s14 are left out: their rankings and scores equal s07's.", fontsize=11)
    written.append(_save(fig, out / "recall_at_k.png"))

    # 2. MRR with bootstrap CIs
    stats = []
    for sid, run in study.items():
        values = [q["metrics"]["mrr"] for q in run["per_question"]]
        mean, lo, hi = paired_bootstrap(values, n_boot=N_BOOT, seed=SEED)
        stats.append((sid, mean, lo, hi))
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(stats))
    means = [s[1] for s in stats]
    err = [[s[1] - s[2] for s in stats], [s[3] - s[1] for s in stats]]
    ax.barh(y, means, xerr=err, capsize=3, color=PALETTE[0], height=0.7)
    ax.set_yticks(y, [names[s[0]] for s in stats], fontsize=7)
    ax.invert_yaxis()
    ax.set(title=f"MRR per run with 95% bootstrap CI ({N_BOOT:,} resamples of questions)",
           xlabel="MRR (mean reciprocal rank of the first relevant chunk, 0 to 1)", xlim=(0, 1))
    ax.grid(axis="x", alpha=0.3)
    written.append(_save(fig, out / "mrr_ci.png"))

    # 3. quality vs latency (s13 and s14 run the s07 pipeline and score the same, so they share its point)
    shown = [sid for sid in study if sid not in ("s13", "s14")]
    d = df.loc[shown]
    fig, ax = plt.subplots(figsize=(9, 6))
    sizes = 30 + 300 * d["index_mib"] / max(d["index_mib"].max(), 1e-9)
    ax.scatter(d["latency_mean_ms"], d["mrr"], s=sizes, alpha=0.75, color=PALETTE[0],
               edgecolors="white", linewidths=1.5)
    for sid in shown:
        text = "s07 (also s13, s14)" if sid == "s07" and "s13" in study else sid
        ax.annotate(text, (d.loc[sid, "latency_mean_ms"], d.loc[sid, "mrr"]), textcoords="offset points",
                    xytext=SCATTER_LABEL_OFFSETS.get(sid, (7, 4)), fontsize=8, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if sid in SCATTER_LABEL_OFFSETS else None)
    ax.set_xscale("log")
    ax.set(title="MRR against mean search latency (circle area ~ index size in MiB)",
           xlabel="Mean search latency per question (ms, log scale, one CPU)", ylabel="MRR (0 to 1)", ylim=(0, 1))
    ax.grid(alpha=0.25, which="both")
    written.append(_save(fig, out / "mrr_vs_latency.png"))

    # 4. per question type heatmap
    bt = by_type_table(runs)
    bt["sid"] = bt["run_id"].map({run["meta"]["run_id"]: sid for sid, run in study.items()})
    table = bt.pivot_table(index="sid", columns="type", values="mrr").reindex(list(study))
    n_per_type = bt.groupby("type")["n"].first()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(table.columns)), [f"{t}\n(n={n_per_type[t]})" for t in table.columns], fontsize=8)
    ax.set_yticks(range(len(table.index)), [names[s] for s in table.index], fontsize=7)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
    ax.set(title="MRR by question type (darker is better)", xlabel="Question type", ylabel="Run")
    fig.colorbar(im, ax=ax, label="MRR (0 to 1)")
    written.append(_save(fig, out / "mrr_by_type.png"))
    return written


def _panel_colours(sids: list[str]) -> dict[str, str]:
    """Fixed colours for the shared baselines; the other runs take the next free slots in order."""
    free = [c for c in PALETTE if c not in FIXED_COLOURS.values()]
    return {sid: FIXED_COLOURS.get(sid) or free.pop(0) for sid in sids}


def _spread(ends: list[list], gap: float) -> list[tuple[float, str]]:
    """Label heights for line ends, moved apart so that no two are closer than `gap`."""
    ends = sorted(ends)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    return [(y, sid) for y, sid in ends]


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--study-dir", type=Path, default=ROOT / "configs" / "study")
    ap.add_argument("--out", type=Path, default=ROOT / "study")
    ap.add_argument("--copy-runs", action="store_true", help="copy the study runs to <out>/runs/")
    args = ap.parse_args()

    expected = sorted(Path(p).stem.split("_")[0] for p in study_configs(args.study_dir).values())
    study = load_study(args.runs_dir, args.study_dir)
    if not study:
        print(f"No study runs found in {args.runs_dir}. Run: ragbench run {args.study_dir}/*.yaml", file=sys.stderr)
        return 1
    missing = [s for s in expected if s not in study]
    hashes = {r["meta"].get("data_hash") for r in study.values()}
    if len(hashes) > 1:
        print(f"Study runs were made on different corpus data: {sorted(hashes)}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.md").write_text(results_md(study, missing), encoding="utf-8")
    (args.out / "comparisons.md").write_text(comparisons_md(study), encoding="utf-8")
    written = [args.out / "results.md", args.out / "comparisons.md", *figures(study, args.out / "figures")]
    if args.copy_runs:
        dest = args.out / "runs"
        dest.mkdir(parents=True, exist_ok=True)
        for run in study.values():
            rid = run["meta"]["run_id"]
            if not (dest / rid).exists():
                shutil.copytree(args.runs_dir / rid, dest / rid)
            written.append(dest / rid)
    for p in written:
        print(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    if missing:
        print(f"warning: no run for {', '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
