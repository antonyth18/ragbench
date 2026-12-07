"""Command-line interface.

    ragbench validate CORPUS_DIR   check a corpus folder and its gold questions
    ragbench run CONFIG.yaml       run one configuration and store the results
    ragbench runs                  list stored runs
    ragbench verify RUN_ID         re-run a stored run and check the metrics are identical
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config
from .corpus import CorpusError, load_corpus
from .runner import run_experiment, verify_run
from .store import DEFAULT_RUNS_DIR, RunNotFound, list_runs, load_run

log = logging.getLogger("ragbench")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench", description="RAG retrieval benchmark workbench")
    parser.add_argument("--version", action="version", version=f"ragbench {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="where runs are stored (default: runs)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check a corpus folder and its gold questions")
    p.add_argument("corpus", type=Path)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("run", help="run one configuration and store the results")
    p.add_argument("config", type=Path)
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("runs", help="list stored runs")
    p.set_defaults(func=_cmd_runs)

    p = sub.add_parser("verify", help="re-run a stored run and check the metrics are identical")
    p.add_argument("run_id")
    p.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        return args.func(args)
    except (ConfigError, CorpusError, RunNotFound) as exc:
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
    path = run_experiment(cfg, args.runs_dir)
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
    report = verify_run(args.run_id, args.runs_dir)
    if report.identical:
        print(f"Run {report.run_id} reproduced: metrics and rankings are identical.")
        return 0
    print(f"Run {report.run_id} did NOT reproduce:")
    for d in report.differences:
        print(f"  - {d}")
    return 1


def _print_metrics(run_id: str, name: str, metrics: dict) -> None:
    o = metrics["overall"]
    print(f"\nRun {run_id}  ({name})")
    print(f"  questions:   {o['n_questions']}")
    print(f"  MRR:         {o['mrr']:.3f}")
    for key in sorted((k for k in o if k.startswith("recall@")), key=lambda k: int(k.split("@")[1])):
        k = key.split("@")[1]
        print(f"  recall@{k:<4} {o[key]:.3f}    nDCG@{k:<4} {o[f'ndcg@{k}']:.3f}")
    lat = metrics["latency_ms"]
    print(f"  latency:     mean {lat['mean']:.2f} ms, p95 {lat['p95']:.2f} ms")
    idx = metrics["index"]
    print(f"  index:       {idx['n_chunks']} chunks, {idx['index_bytes'] / 1024:.1f} KiB")


if __name__ == "__main__":
    sys.exit(main())
