"""Run storage: one folder per run under the runs directory.

    runs/<run_id>/
      config.json         the full, validated config (every default filled in)
      meta.json           run id, hashes, timestamps, software versions
      metrics.json        aggregate metrics, per question type, latency, index size
      per_question.jsonl  for each question: gold spans, retrieved chunks, hits, metrics

A run folder is written to a temporary name first and renamed when complete,
so a crash never leaves a half-written run that looks finished.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .config import RunConfig, parse_config

DEFAULT_RUNS_DIR = Path("runs")


class RunNotFound(Exception):
    pass


def new_run_id(cfg: RunConfig, runs_dir: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}-{cfg.config_hash()[:6]}"
    run_id, n = base, 2
    while (runs_dir / run_id).exists():
        run_id, n = f"{base}-{n}", n + 1
    return run_id


def write_run(
    runs_dir: Path,
    run_id: str,
    cfg: RunConfig,
    meta: dict,
    metrics: dict,
    per_question: list[dict],
) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    final = runs_dir / run_id
    tmp = runs_dir / f".{run_id}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    _write_json(tmp / "config.json", cfg.model_dump(mode="json"))
    _write_json(tmp / "meta.json", meta)
    _write_json(tmp / "metrics.json", metrics)
    with (tmp / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for row in per_question:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.rename(final)
    return final


def list_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[dict]:
    """Meta and headline metrics of every complete run, newest first."""
    if not runs_dir.is_dir():
        return []
    runs = []
    for d in runs_dir.iterdir():
        if d.is_dir() and not d.name.startswith(".") and (d / "meta.json").is_file():
            meta = _read_json(d / "meta.json")
            meta["metrics"] = _read_json(d / "metrics.json")
            runs.append(meta)
    return sorted(runs, key=lambda m: m["run_id"], reverse=True)


def load_run(run_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> dict:
    d = runs_dir / run_id
    if not (d / "meta.json").is_file():
        raise RunNotFound(f"No run '{run_id}' in {runs_dir}")
    with (d / "per_question.jsonl").open(encoding="utf-8") as f:
        per_question = [json.loads(line) for line in f if line.strip()]
    return {
        "config": parse_config(_read_json(d / "config.json"), source=f"{d}/config.json"),
        "meta": _read_json(d / "meta.json"),
        "metrics": _read_json(d / "metrics.json"),
        "per_question": per_question,
    }


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
