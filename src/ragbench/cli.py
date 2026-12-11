"""Command-line interface.

    ragbench validate CORPUS_DIR   check a corpus folder and its gold questions
    ragbench run CONFIG.yaml...    run one or more configurations and store the results
    ragbench runs                  list stored runs
    ragbench verify RUN_ID         re-run a stored run and check the metrics are identical
    ragbench cache [--clear]       show (or delete) cached BM25 indexes and embeddings
    ragbench ui [--port 8501] [--host localhost]   start the web dashboard
    ragbench verify-all [RUN_ID...] re-run many runs without the cache and write a report
    ragbench init [FOLDER]         create a workspace with the sample corpus and configs
    ragbench demo [FOLDER]         init, run a BM25 and a dense config, start the dashboard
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
from .workspace import DEFAULT_WORKSPACE, WorkspaceError, init_workspace, is_workspace, working_directory

log = logging.getLogger("ragbench")


def _own_info_only(record: logging.LogRecord) -> bool:
    """Keep ragbench's INFO lines and every library's warnings; drop library INFO chatter."""
    return record.levelno >= logging.WARNING or record.name == "ragbench" or record.name.startswith("ragbench.")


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

    p = sub.add_parser("run", help="run one or more configurations and store the results")
    p.add_argument("config", type=Path, nargs="+", help="config files, run one after another")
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
    p.add_argument("--host", default="localhost",
                   help="address to listen on (default localhost: this computer only; 0.0.0.0 for the network)")
    p.set_defaults(func=_cmd_ui)

    p = sub.add_parser("verify-all", help="re-run many runs without the cache and write a reproducibility report")
    p.add_argument("run_ids", nargs="*", help="default: every run of a config in --study-dir, or all runs if none")
    p.add_argument("--study-dir", type=Path, default=Path("configs/study"))
    p.add_argument("--report", type=Path, default=Path("study/reproducibility.md"))
    p.set_defaults(func=_cmd_verify_all)

    p = sub.add_parser("init", help="create a workspace with the sample corpus and configs")
    p.add_argument("folder", type=Path, nargs="?", default=DEFAULT_WORKSPACE)
    p.add_argument("--force", action="store_true", help="replace existing files that differ from the bundled ones")
    p.set_defaults(func=_cmd_init)

    p = sub.add_parser("demo", help="create a workspace, run a BM25 and a dense config, start the dashboard")
    p.add_argument("folder", type=Path, nargs="?", default=DEFAULT_WORKSPACE)
    p.add_argument("--no-ui", action="store_true", help="do not start the dashboard")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--host", default="localhost", help="address the dashboard listens on (default localhost)")
    p.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if not args.verbose:
        # Libraries such as the Hugging Face HTTP client log every request at INFO.
        # Without -v, show INFO only from ragbench itself and warnings from everyone.
        for handler in logging.getLogger().handlers:
            handler.addFilter(_own_info_only)
    try:
        return args.func(args)
    except (ConfigError, CorpusError, RunNotFound, ModelError, WorkspaceError) as exc:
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
    failed = run_configs(args.config, args.runs_dir, args.cache_dir, use_cache=not args.no_cache)
    return 2 if failed else 0


def run_configs(paths: list[Path], runs_dir: Path, cache_dir: Path, use_cache: bool = True) -> list[Path]:
    """Run configs one after another. A failing config is reported and the rest still run.

    Returns the configs that failed.
    """
    failed: list[Path] = []

    def prefix(path: Path) -> str:
        return "Error: " if len(paths) == 1 else f"Error in {path}: "

    for n, path in enumerate(paths, start=1):
        if len(paths) > 1:
            print(f"\n[{n}/{len(paths)}] {path}", flush=True)
        try:
            cfg = load_config(path)
            run_path = run_experiment(cfg, runs_dir, cache_dir, use_cache=use_cache)
            run = load_run(run_path.name, runs_dir)
            _print_metrics(run["meta"]["run_id"], cfg.name, run["metrics"])
        except (ConfigError, CorpusError, ModelError) as exc:
            print(f"{prefix(path)}{exc}", file=sys.stderr)
            failed.append(path)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next config
            log.exception("Run of %s failed", path)
            print(f"{prefix(path)}{type(exc).__name__}: {exc}", file=sys.stderr)
            failed.append(path)
    if len(paths) > 1:
        ok = len(paths) - len(failed)
        line = f"\n{ok} of {len(paths)} configs ran."
        if failed:
            line += " Failed: " + ", ".join(str(f) for f in failed)
        print(line)
    return failed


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
    return start_ui(args.port, Path.cwd(), args.runs_dir, args.cache_dir, host=args.host)


def port_in_use(port: int) -> bool:
    """True if something on this computer already accepts connections on the port."""
    import socket

    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.5)
                if sock.connect_ex((address, port)) == 0:
                    return True
        except OSError:  # e.g. no IPv6 on this machine
            continue
    return False


def _port_error(port: int) -> int:
    print(
        f"Error: port {port} is already in use (perhaps by another ragbench dashboard). "
        f"Stop that program, or choose another port: --port {port + 1}",
        file=sys.stderr,
    )
    return 2


def start_ui(port: int, root: Path, runs_dir: Path, cache_dir: Path, host: str = "localhost") -> int:
    import subprocess

    if port_in_use(port):
        return _port_error(port)
    app = Path(__file__).parent / "ui" / "app.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.address", host,
        "--server.port", str(port),
        "--server.headless", "true",  # no first-run email prompt; the URL is logged below
        "--browser.gatherUsageStats", "false",
        "--",
        "--root", str(root.resolve()),
        "--runs-dir", str(runs_dir.resolve()),
        "--cache-dir", str(cache_dir.resolve()),
    ]
    url_host = "localhost" if host in ("localhost", "127.0.0.1", "0.0.0.0", "::") else host
    log.info("Starting the dashboard on http://%s:%d (Ctrl+C to stop)", url_host, port)
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


def _cmd_init(args: argparse.Namespace) -> int:
    result = init_workspace(args.folder, force=args.force)
    _print_init(result)
    print("\nNext:")
    print(f"  cd {args.folder}")
    print("  ragbench run configs/bm25_section_1000.yaml")
    print("  ragbench ui")
    return 0


def _print_init(result) -> None:
    folder = result.folder
    if result.created:
        print(f"Created in {folder}:")
        for group, label in (("corpora/", "sample corpus"), ("configs/", "configs"), ("runs/", "runs folder"),
                             ("cache/", "cache folder")):
            items = [p for p in result.created if p.startswith(group)]
            if items:
                print(f"  {group:<10} {label} ({len(items)} files)" if group in ("corpora/", "configs/")
                      else f"  {group:<10} {label}")
    if result.overwritten:
        print(f"Replaced {len(result.overwritten)} files with the bundled versions (--force).")
    if result.unchanged:
        print(f"{len(result.unchanged)} bundled files were already present and unchanged.")
    if not (result.created or result.overwritten):
        print(f"{folder} is already a complete workspace; nothing was changed.")


DEMO_CONFIGS = ["configs/bm25_section_1000.yaml", "configs/dense_minilm_section_1000.yaml"]


def _cmd_demo(args: argparse.Namespace) -> int:
    folder: Path = args.folder
    if is_workspace(folder):
        print(f"Using the existing workspace {folder}.")
    else:
        _print_init(init_workspace(folder))
    print(
        "\nRunning two configs on the sample corpus (4 Indian Acts, 48 questions):\n"
        "  1. BM25 over section chunks (a few seconds)\n"
        "  2. dense retrieval with all-MiniLM-L6-v2 over section chunks. The first time, this downloads\n"
        "     the model from Hugging Face (about 90 MB) and embeds about 800 chunks on the CPU\n"
        "     (typically under two minutes).\n",
        flush=True,
    )
    if not args.no_ui and port_in_use(args.port):  # say so now, not after the runs
        return _port_error(args.port)
    with working_directory(folder):
        failed = run_configs([Path(c) for c in DEMO_CONFIGS], Path("runs"), Path("cache"))
        if failed:
            print("\nSome demo runs failed (see above); the dashboard shows the runs that worked.", file=sys.stderr)
        if args.no_ui:
            print(f"\nDone. To look at the results: cd {folder} && ragbench ui")
            return 2 if failed else 0
        code = start_ui(args.port, Path.cwd(), Path("runs"), Path("cache"), host=args.host)
    return 2 if failed else code


def _cmd_verify_all(args: argparse.Namespace) -> int:
    from .verify_all import verify_all

    report = verify_all(args.run_ids, args.runs_dir, args.cache_dir, args.study_dir, args.report)
    for row in report.rows:
        print(f"{row.run_id:<26} {row.config:<40} {'identical' if row.identical else 'DIFFERENT'}")
    print(f"\n{report.n_identical} of {len(report.rows)} runs reproduced identically. Report: {args.report}")
    return 0 if report.all_identical else 1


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
