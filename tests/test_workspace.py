"""Bundled sample data, `ragbench init`, `ragbench demo`, multi-config `run` and `verify-all`."""

import sys
from pathlib import Path

import pytest

from ragbench import cli
from ragbench.cli import main
from ragbench.config import parse_config
from ragbench.corpus import load_corpus
from ragbench.runner import run_experiment
from ragbench.store import list_runs
from ragbench.workspace import WorkspaceError, bundled_files, init_workspace, is_workspace

ROOT = Path(__file__).parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"
sys.path.insert(0, str(ROOT / "scripts"))
import sync_package_data  # noqa: E402


# --- bundled data ------------------------------------------------------------------------

def test_package_copies_match_the_repository():
    """corpora/indian_acts and configs/ are the source of truth; fix with scripts/sync_package_data.py."""
    want = sync_package_data.expected()
    data = sync_package_data.DATA
    packaged = {p for p in data.rglob("*") if p.is_file()}
    stale = sorted(str(p.relative_to(ROOT)) for p in packaged - set(want))
    missing = sorted(str(p.relative_to(ROOT)) for p in set(want) - packaged)
    differ = sorted(str(dst.relative_to(ROOT)) for dst, src in want.items() if dst.exists() and dst.read_bytes() != src.read_bytes())
    assert not (stale or missing or differ), (
        f"package data out of date (run python scripts/sync_package_data.py): "
        f"missing {missing}, differ {differ}, not in repository {stale}"
    )


def test_bundled_files_have_corpus_and_configs_but_no_pdfs():
    files = bundled_files()
    assert "corpora/indian_acts/questions.jsonl" in files
    assert len([p for p in files if p.startswith("corpora/indian_acts/docs/")]) == 4
    assert "configs/bm25_section_1000.yaml" in files and "configs/dense_minilm_section_1000.yaml" in files
    assert "configs/smoke_test.yaml" not in files
    assert not any(p.endswith(".pdf") or "/raw/" in p for p in files)


def test_bundled_corpus_validates(tmp_path):
    init_workspace(tmp_path / "ws")
    corpus = load_corpus(tmp_path / "ws" / "corpora" / "indian_acts")
    assert len(corpus.documents) == 4 and len(corpus.questions) == 48
    assert corpus.data_hash == load_corpus(ROOT / "corpora" / "indian_acts").data_hash


# --- init ----------------------------------------------------------------------------------

def test_init_creates_workspace(tmp_path, capsys):
    ws = tmp_path / "ws"
    assert main(["init", str(ws)]) == 0
    out = capsys.readouterr().out
    assert "corpora/" in out and "configs/" in out and "Next:" in out and "ragbench run configs/bm25_section_1000.yaml" in out
    assert is_workspace(ws)
    for sub in ("corpora/indian_acts/corpus.yaml", "configs/bm25_section_1000.yaml", "runs", "cache"):
        assert (ws / sub).exists()


def test_init_twice_changes_nothing(tmp_path, capsys):
    ws = tmp_path / "ws"
    init_workspace(ws)
    result = init_workspace(ws)
    assert result.created == [] and result.overwritten == [] and len(result.unchanged) == len(bundled_files())


def test_init_refuses_to_overwrite_changed_files(tmp_path, capsys):
    ws = tmp_path / "ws"
    init_workspace(ws)
    cfg = ws / "configs" / "bm25_section_1000.yaml"
    cfg.write_text("name: mine\n")
    with pytest.raises(WorkspaceError, match="already exist with different content"):
        init_workspace(ws)
    assert cfg.read_text() == "name: mine\n"
    assert main(["init", str(ws)]) == 2
    assert "--force" in capsys.readouterr().err
    result = init_workspace(ws, force=True)
    assert result.overwritten == ["configs/bm25_section_1000.yaml"]
    assert cfg.read_text() != "name: mine\n"


def test_init_refuses_a_file_as_folder(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(WorkspaceError, match="not a folder"):
        init_workspace(tmp_path / "file")


# --- demo ------------------------------------------------------------------------------------

def test_demo_without_ui(tmp_path, capsys, fake_models, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "ws", "--no-ui"]) == 0
    out = capsys.readouterr().out
    assert "about 90 MB" in out and "2 of 2 configs ran." in out
    runs = list_runs(tmp_path / "ws" / "runs")
    assert sorted(r["name"] for r in runs) == ["bm25-section-1000", "dense-minilm-section-1000"]
    assert Path.cwd() == tmp_path  # the working folder is restored
    assert main(["demo", "ws", "--no-ui"]) == 0  # second time: reuses the workspace
    assert "Using the existing workspace" in capsys.readouterr().out


# --- multi-config run --------------------------------------------------------------------------

def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_run_several_configs_continues_after_a_failure(tmp_path, capsys):
    good1 = _write(tmp_path / "a.yaml", f"name: a\ncorpus: {FIXTURE}\nchunker: {{type: fixed, size: 200, overlap: 40}}\n")
    bad = _write(tmp_path / "b.yaml", f"name: b\ncorpus: {FIXTURE}\nchunker: {{type: fixed, size: 10, overlap: 20}}\n")
    missing_corpus = _write(tmp_path / "c.yaml", "name: c\ncorpus: nowhere\n")
    good2 = _write(tmp_path / "d.yaml", f"name: d\ncorpus: {FIXTURE}\nchunker: {{type: section}}\n")
    runs = tmp_path / "runs"
    code = main(["--runs-dir", str(runs), "--cache-dir", str(tmp_path / "cache"),
                 "run", str(good1), str(bad), str(missing_corpus), str(good2)])
    assert code == 2
    captured = capsys.readouterr()
    assert f"Error in {bad}" in captured.err and "overlap" in captured.err
    assert f"Error in {missing_corpus}" in captured.err and "Corpus folder not found" in captured.err
    assert "2 of 4 configs ran. Failed:" in captured.out
    assert sorted(r["name"] for r in list_runs(runs)) == ["a", "d"]


def test_run_several_configs_all_ok(tmp_path, capsys):
    cfgs = [_write(tmp_path / f"{n}.yaml", f"name: {n}\ncorpus: {FIXTURE}\n") for n in ("x", "y")]
    assert main(["--runs-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "c"), "run", *map(str, cfgs)]) == 0
    assert "2 of 2 configs ran." in capsys.readouterr().out


# --- verify-all ----------------------------------------------------------------------------------

def _study(tmp_path):
    study = tmp_path / "configs" / "study"
    study.mkdir(parents=True)
    raws = {
        "s01.yaml": {"name": "s01", "corpus": str(FIXTURE), "chunker": {"type": "fixed", "size": 200, "overlap": 40}},
        "s02.yaml": {"name": "s02", "corpus": str(FIXTURE), "chunker": {"type": "section", "max_size": 300}},
    }
    import yaml

    for name, raw in raws.items():
        (study / name).write_text("# test\n" + yaml.safe_dump(raw))
    runs, cache = tmp_path / "runs", tmp_path / "cache"
    ids = [run_experiment(parse_config(r), runs, cache).name for r in raws.values()]
    other = run_experiment(parse_config({"name": "other", "corpus": str(FIXTURE)}), runs, cache).name
    return study, runs, cache, ids, other


def test_verify_all_defaults_to_study_runs_and_writes_report(tmp_path, capsys):
    study, runs, cache, ids, other = _study(tmp_path)
    report = tmp_path / "study" / "reproducibility.md"
    code = main(["--runs-dir", str(runs), "--cache-dir", str(cache), "verify-all",
                 "--study-dir", str(study), "--report", str(report)])
    assert code == 0
    out = capsys.readouterr().out
    assert "2 of 2 runs reproduced identically" in out and other not in out
    text = report.read_text()
    assert "| Run | Config | Identical | Differences |" in text
    for rid in ids:
        assert f"| {rid} | {study}/" in text and "| yes | none |" in text
    assert "cache disabled" in text


def test_verify_all_reports_differences(tmp_path, capsys):
    study, runs, cache, ids, other = _study(tmp_path)
    # change a stored metric so the re-run differs
    import json

    metrics = runs / ids[0] / "metrics.json"
    data = json.loads(metrics.read_text())
    data["overall"]["mrr"] = 0.123
    metrics.write_text(json.dumps(data))
    report = tmp_path / "rep.md"
    code = main(["--runs-dir", str(runs), "--cache-dir", str(cache), "verify-all", ids[0], other,
                 "--study-dir", str(study), "--report", str(report)])
    assert code == 1
    text = report.read_text()
    assert f"| {ids[0]} |" in text and "| no | metrics.overall differs" in text
    assert f"| {other} | other | yes | none |" in text
    assert "1 of 2 runs reproduced identically" in capsys.readouterr().out


def test_verify_all_without_study_configs_checks_all_runs(tmp_path, capsys):
    study, runs, cache, ids, other = _study(tmp_path)
    code = main(["--runs-dir", str(runs), "--cache-dir", str(cache), "verify-all",
                 "--study-dir", str(tmp_path / "empty"), "--report", str(tmp_path / "r.md")])
    assert code == 0
    assert "3 of 3 runs reproduced identically" in capsys.readouterr().out


def _listening_socket():
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock


def test_port_in_use_detects_a_listening_port():
    sock = _listening_socket()
    try:
        assert cli.port_in_use(sock.getsockname()[1])
    finally:
        port = sock.getsockname()[1]
        sock.close()
    assert not cli.port_in_use(port)


def test_ui_on_a_busy_port_is_a_plain_error(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sock = _listening_socket()
    port = sock.getsockname()[1]
    try:
        assert cli.main(["ui", "--port", str(port)]) == 2
    finally:
        sock.close()
    err = capsys.readouterr().err
    assert f"port {port} is already in use" in err and f"--port {port + 1}" in err


def test_demo_checks_the_port_before_running_anything(tmp_path, capsys):
    sock = _listening_socket()
    port = sock.getsockname()[1]
    try:
        assert cli.main(["demo", str(tmp_path / "ws"), "--port", str(port)]) == 2
    finally:
        sock.close()
    assert "already in use" in capsys.readouterr().err
    assert not (tmp_path / "ws" / "runs").exists() or not any((tmp_path / "ws" / "runs").iterdir())
