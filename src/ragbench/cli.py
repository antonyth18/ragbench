"""Command-line interface.

    ragbench validate CORPUS_DIR   check a corpus folder and its gold questions
    ragbench run CONFIG.yaml       run one configuration and store the results
    ragbench runs                  list stored runs
    ragbench verify RUN_ID         re-run a stored run and check the metrics are identical
    ragbench cache [--clear]       show (or delete) cached BM25 indexes and embeddings
    ragbench ui [--port 8501]      start the web dashboard
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .cache import DEFAULT_CACHE_DIR, cache_summary, clear_cache
from .config import ConfigError, load_config
from .corpus import CorpusError, load_corpus
from .models import ModelError
from .runner import run_experiment, verify_run
from .store import DEFAULT_RUNS_DIR, RunNotFound, list_runs, load_run

log = logging.getLogger("ragbench")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench", description="RAG retrieval benchmark workbench")
    parser.add_argument("--version", action="version", version=f"ragbench {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="where runs are stored (default: runs)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="where index pieces are cached (default: cache)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check a corpus folder and its gold questions")
    p.add_argument("corpus", type=Path)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("run", help="run one configuration and store the results")
    p.add_argument("config", type=Path)
    p.add_argument("--no-cache", action="store_true", help="build everything from scratch and store nothing")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("runs", help="list stored runs")
    p.set_defaults(func=_cmd_runs)

    p = sub.add_parser("verify", help="re-run a stored run and check the metrics are identical")
    p.add_argument("run_id")
    p.add_argument("--use-cache", action="store_true", help="reuse cached index pieces (default: rebuild everything)")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("cache", help="show cached BM25 indexes and embeddings")
    p.add_argument("--clear", action="store_true", help="delete every cache entry")
    p.set_defaults(func=_cmd_cache)

    p = sub.add_parser("ui", help="start the web dashboard (Streamlit)")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(func=_cmd_ui)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        return args.func(args)
    except (ConfigError, CorpusError, RunNotFound, ModelError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _cmd_validate(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.corpus)
    types = Counter(q.qtype for q in corpus.questions)
    n_spans = sum(len(q.gold) for q in corpus.questions)
    n_chars = sum(len(d.text) for d in corpus.documents.values())
    print(f"Corpus '{corpus.name}' is valid.")
    print(f"  documents:  {len(corpus.documents)} ({n_chars:,} characters)")
    print(f"  questions:  {len(corpus.questions)} with {n_spans} gold passages")
    print("  by type:    " + ", ".join(f"{t} {n}" for t, n in sorted(types.items())))
    print(f"  data hash:  {corpus.data_hash}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    path = run_experiment(cfg, args.runs_dir, args.cache_dir, use_cache=not args.no_cache)
    run = load_run(path.name, args.runs_dir)
    _print_metrics(run["meta"]["run_id"], cfg.name, run["metrics"])
    return 0


def _cmd_runs(args: argparse.Namespace) -> int:
    runs = list_runs(args.runs_dir)
    if not runs:
        print(f"No runs in {args.runs_dir} yet. Start one with: ragbench run CONFIG.yaml")
        return 0
    print(f"{'RUN ID':<26} {'NAME':<28} {'MRR':>6} {'R@5':>6} {'CORPUS':<20}")
    for r in runs:
        o = r["metrics"]["overall"]
        r5 = f"{o['recall@5']:.3f}" if "recall@5" in o else "-"
        print(f"{r['run_id']:<26} {r['name'][:28]:<28} {o['mrr']:>6.3f} {r5:>6} {r['corpus_name'][:20]:<20}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_run(args.run_id, args.runs_dir, args.cache_dir, use_cache=args.use_cache)
    if report.identical:
        print(f"Run {report.run_id} reproduced: metrics and rankings are identical.")
        return 0
    print(f"Run {report.run_id} did NOT reproduce:")
    for d in report.differences:
        print(f"  - {d}")
    return 1


def _cmd_cache(args: argparse.Namespace) -> int:
    if args.clear:
        n = clear_cache(args.cache_dir)
        print(f"Removed {n} cache entries from {args.cache_dir}.")
        return 0
    summary = cache_summary(args.cache_dir)
    if not summary:
        print(f"Cache {args.cache_dir} is empty.")
        return 0
    print(f"{'KIND':<14} {'ENTRIES':>8} {'SIZE':>12}")
    for kind, s in summary.items():
        print(f"{kind:<14} {s['entries']:>8} {s['bytes'] / 1024 / 1024:>9.1f} MiB")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import subprocess

    app = Path(__file__).parent / "ui" / "app.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", str(args.port),
        "--server.headless", "true",  # no first-run email prompt; the URL is logged below
        "--browser.gatherUsageStats", "false",
        "--",
        "--root", str(Path.cwd()),
        "--runs-dir", str(args.runs_dir.resolve()),
        "--cache-dir", str(args.cache_dir.resolve()),
    ]
    log.info("Starting the dashboard on http://localhost:%d (Ctrl+C to stop)", args.port)
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


def _print_metrics(run_id: str, name: str, metrics: dict) -> None:
    o = metrics["overall"]
    print(f"\nRun {run_id}  ({name})")
    print(f"  questions:   {o['n_questions']}")
    print(f"  MRR:         {o['mrr']:.3f}")
    for key in sorted((k for k in o if k.startswith("recall@")), key=lambda k: int(k.split("@")[1])):
        k = key.split("@")[1]
        print(f"  recall@{k:<4} {o[key]:.3f}    hit@{k:<4} {o[f'hit@{k}']:.3f}    nDCG@{k:<4} {o[f'ndcg@{k}']:.3f}")
    lat = metrics["latency_ms"]
    print(f"  latency:     mean {lat['mean']:.2f} ms, p95 {lat['p95']:.2f} ms")
    idx = metrics["index"]
    print(f"  index:       {idx['n_chunks']} chunks, {idx['index_bytes'] / 1024:.1f} KiB")


if __name__ == "__main__":
    sys.exit(main())
