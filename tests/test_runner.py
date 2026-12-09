"""End-to-end: a run is stored completely and re-running it gives identical results."""

import json
import shutil
from pathlib import Path

from ragbench.cli import main
from ragbench.config import parse_config
from ragbench.runner import DETERMINISTIC_KEYS, run_experiment, verify_run
from ragbench.store import list_runs, load_run

FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"


def make_config(corpus: Path, **overrides):
    raw = {
        "name": "test-bm25",
        "corpus": str(corpus),
        "chunker": {"type": "fixed", "size": 200, "overlap": 40},
        "k_values": [1, 3, 5],
    }
    raw.update(overrides)
    return parse_config(raw)


def test_run_stores_every_file(tmp_path):
    cfg = make_config(FIXTURE)
    path = run_experiment(cfg, tmp_path / "runs", tmp_path / "cache")
    assert sorted(p.name for p in path.iterdir()) == [
        "config.json", "meta.json", "metrics.json", "per_question.jsonl",
    ]
    run = load_run(path.name, tmp_path / "runs")
    assert run["config"] == cfg  # the full config round-trips
    assert run["meta"]["config_hash"] == cfg.config_hash()
    assert run["metrics"]["overall"]["n_questions"] == 6
    first = run["per_question"][0]
    assert len(first["retrieved"]) == 5 and first["gold"][0]["text"]
    assert not list((tmp_path / "runs").glob(".*.partial"))


def test_same_config_twice_gives_identical_metrics(tmp_path):
    cfg = make_config(FIXTURE)
    a = load_run(run_experiment(cfg, tmp_path / "runs", tmp_path / "cache").name, tmp_path / "runs")
    b = load_run(run_experiment(cfg, tmp_path / "runs", tmp_path / "cache").name, tmp_path / "runs")
    assert a["meta"]["run_id"] != b["meta"]["run_id"]
    for key in DETERMINISTIC_KEYS:
        assert a["metrics"][key] == b["metrics"][key]
    assert [r["retrieved"] for r in a["per_question"]] == [r["retrieved"] for r in b["per_question"]]


def test_verify_detects_changed_data(tmp_path):
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE, corpus)
    runs = tmp_path / "runs"
    run_id = run_experiment(make_config(corpus), runs, tmp_path / "cache").name
    assert verify_run(run_id, runs, tmp_path / "cache").identical

    lines = (corpus / "questions.jsonl").read_text().splitlines()
    q = json.loads(lines[0])
    q["question"] = "dog leash rule in parks"
    lines[0] = json.dumps(q)
    (corpus / "questions.jsonl").write_text("\n".join(lines) + "\n")

    report = verify_run(run_id, runs, tmp_path / "cache")
    assert not report.identical
    assert any("corpus data changed" in d for d in report.differences)


def test_cli_run_and_list(tmp_path, capsys):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"name: cli-test\ncorpus: {FIXTURE}\nchunker: {{type: fixed, size: 300, overlap: 30}}\n")
    runs = tmp_path / "runs"
    assert main(["--runs-dir", str(runs), "--cache-dir", str(tmp_path / "cache"), "run", str(cfg_path)]) == 0
    assert "MRR:" in capsys.readouterr().out
    assert len(list_runs(runs)) == 1
    assert main(["--runs-dir", str(runs), "runs"]) == 0
    assert "cli-test" in capsys.readouterr().out


def test_cli_reports_bad_config_without_traceback(tmp_path, capsys):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("name: x\ncorpus: nowhere\nchunker: {type: fixed, size: 10, overlap: 20}\n")
    assert main(["run", str(cfg_path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error:") and "overlap" in err
