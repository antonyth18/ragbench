"""Dashboard pages, driven with streamlit's AppTest (no browser, no server)."""

import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragbench.config import parse_config
from ragbench.runner import run_experiment
from ragbench.store import load_run

APP = str(Path(__file__).parents[1] / "src" / "ragbench" / "ui" / "app.py")
FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project folder with corpora/mini_corpus and empty runs/ and cache/, used by the app."""
    root = tmp_path / "project"
    shutil.copytree(FIXTURE, root / "corpora" / "mini_corpus")
    (root / "configs").mkdir()
    monkeypatch.setenv("RAGBENCH_ROOT", str(root))
    monkeypatch.setenv("RAGBENCH_RUNS_DIR", str(root / "runs"))
    monkeypatch.setenv("RAGBENCH_CACHE_DIR", str(root / "cache"))
    return root


@pytest.fixture
def downloads(monkeypatch):
    """Record (file_name, bytes) of every download button the pages create."""
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator

    seen: list[tuple[str, bytes]] = []
    original = DeltaGenerator.download_button

    def record(file_name, data):
        seen.append((file_name, data if isinstance(data, bytes) else str(data).encode()))

    def method(self, label, data, file_name=None, *args, **kwargs):  # st.columns(...)[i].download_button
        record(file_name, data)
        return original(self, label, data, file_name, *args, **kwargs)

    def function(label, data, file_name=None, *args, **kwargs):  # st.download_button
        record(file_name, data)
        return original(st._main, label, data, file_name, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", method)
    monkeypatch.setattr(st, "download_button", function)
    return seen


def add_runs(root: Path) -> list[str]:
    ids = []
    for chunker in ({"type": "fixed", "size": 200, "overlap": 40}, {"type": "section", "max_size": 300}):
        cfg = parse_config({"name": f"ui-{chunker['type']}", "corpus": str(root / "corpora" / "mini_corpus"),
                            "chunker": chunker, "k_values": [1, 3, 5]})
        ids.append(run_experiment(cfg, root / "runs", root / "cache").name)
    return ids


def app(page: str | None = None, state: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    for k, v in (state or {}).items():
        at.session_state[k] = v
    if page:
        at.switch_page(f"pages/{page}.py")
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


# --- Runs --------------------------------------------------------------------------------

def test_runs_page_empty_state(project):
    at = app()
    assert "There are no runs" in texts(at.info)
    assert "ragbench run configs/bm25_section_1000.yaml" in texts(at.code)


def test_runs_page_lists_two_runs(project):
    ids = add_runs(project)
    at = app()
    assert "2 runs." in texts(at.caption)
    table = at.dataframe[0].value  # the "All columns" table
    assert sorted(table["run_id"]) == sorted(ids)
    assert set(table["short_label"]) == {"fixed-200 · bm25", "section-300 · bm25"}


def test_runs_page_shows_broken_run_and_keeps_working(project):
    ids = add_runs(project)
    (project / "runs" / ids[0] / "metrics.json").write_text("{ broken")
    at = app()
    err = texts(at.error)
    assert f"Run {ids[0]} could not be read: metrics.json is not valid JSON" in err
    assert "1 runs." in texts(at.caption)
    for page in ("compare", "questions", "status"):
        at.switch_page(f"pages/{page}.py").run()
        assert not at.exception
        assert f"Run {ids[0]} could not be read" in texts(at.error) or page == "status"


# --- Compare ------------------------------------------------------------------------------

def test_compare_two_runs(project):
    ids = add_runs(project)
    at = app("compare", {"selected_runs": ids})
    md = texts(at.markdown)
    assert "Verdict:" in md and "of 6)" in md
    assert len(at.metric) == 4
    assert at.dataframe  # by-type table and question diff
    assert len(at.get("download_button")) == 2


def test_compare_needs_two_runs(project):
    add_runs(project)
    at = app("compare")
    assert "Select at least two runs" in texts(at.info)


# --- Questions ------------------------------------------------------------------------------

def test_questions_page_and_not_found_filter(project):
    ids = add_runs(project)
    newest = load_run(sorted(ids)[-1], project / "runs")
    expected = sorted(q["id"] for q in newest["per_question"] if not any(r["gold_hits"] for r in q["retrieved"]))
    at = app("questions")
    assert at.selectbox(key="questions_run").value == sorted(ids)[-1]
    assert len(at.dataframe[0].value) == 6
    at.radio(key="questions_outcome").set_value("not found in top 5").run()
    assert not at.exception
    assert sorted(at.dataframe[0].value["id"]) == expected
    at.radio(key="questions_outcome").set_value("found in top 1").run()
    found1 = sorted(q["id"] for q in newest["per_question"] if q["retrieved"][0]["gold_hits"])
    assert sorted(at.dataframe[0].value["id"]) == found1


def test_questions_detail_marks_relevant_chunks_and_steps(project):
    add_runs(project)
    at = app("questions")
    first = at.selectbox(key="questions_pick").value
    labels = [e.label for e in at.expander]
    assert any("✓ relevant to gold passage 1" in l for l in labels) or "No retrieved chunk is relevant" in texts(at.warning)
    assert any("<mark>" in h.proto.body for h in at.html)
    next(b for b in at.button if b.label == "Next").click().run()
    assert at.selectbox(key="questions_pick").value != first
    other = at.selectbox(key="questions_other")
    other.set_value(other.options[1]).run()
    assert not at.exception and "Top 5 retrieved chunks of each run" in texts(at.caption)


# --- New run ---------------------------------------------------------------------------------------

def test_new_run_shows_validation_errors(project):
    at = app("new_run")
    assert "is valid: 2 documents, 6 questions" in texts(at.success)
    k_box = next(t for t in at.text_input if t.label == "k values")
    k_box.set_value("1, x").run()
    assert "k values must be whole numbers" in texts(at.error)
    k_box.set_value("1, 3").run()
    at.selectbox(key="chunker.type").set_value("fixed").run()
    at.number_input(key="chunker.fixed.overlap").set_value(600).run()
    err = texts(at.error)
    assert "chunker" in err and "overlap (600) must be smaller than size (512)" in err
    assert next(b for b in at.button if b.label == "Run").disabled


def test_new_run_runs_bm25_end_to_end_and_saves(project):
    at = app("new_run")
    next(t for t in at.text_input if t.label == "Run name").set_value("ui-section").run()
    next(t for t in at.text_input if t.label == "k values").set_value("1, 3, 5").run()
    next(b for b in at.button if b.label == "Run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    runs = list((project / "runs").iterdir())
    assert len(runs) == 1
    assert f"Run **{runs[0].name}** is stored." in texts(at.markdown)
    assert load_run(runs[0].name, project / "runs")["config"].chunker.type == "section"
    next(b for b in at.button if b.label == "Save config").click().run()
    assert (project / "configs" / "ui-section.yaml").is_file()
    # saving again needs the overwrite box
    next(b for b in at.button if b.label == "Save config").click().run()
    assert "already exists" in texts(at.warning)


def test_new_run_reports_model_error_in_plain_words(project, monkeypatch):
    from ragbench import models

    def broken(name, device="cpu"):
        raise models.ModelError(f"Could not load model '{name}'")

    monkeypatch.setattr(models, "load_embedder", broken)
    at = app("new_run")
    at.selectbox(key="retriever.type").set_value("dense").run()
    next(b for b in at.button if b.label == "Run").click().run()
    assert not at.exception
    assert "Could not load model 'sentence-transformers/all-MiniLM-L6-v2'" in texts(at.error)
    assert "Traceback" not in texts(at.error)


# --- Status and exports -------------------------------------------------------------------------------

def test_status_page(project):
    add_runs(project)
    at = app("status")
    md = texts(at.markdown)
    assert "2 runs" in md and "mini_corpus" in md and "valid" in md
    assert at.dataframe[0].value["package"].iloc[0] == "ragbench"


def test_export_buttons_produce_files(project, downloads):
    from datetime import date

    ids = add_runs(project)
    newest = sorted(ids)[-1]
    for page in ("runs", "compare", "questions"):
        app(page, {"selected_runs": ids})
    names = {name: data for name, data in downloads}
    day = date.today().isoformat()
    expected = [
        f"ragbench-runs-{day}.csv",
        f"ragbench-comparison-{day}.md",
        f"ragbench-comparison-{day}.csv",
        f"ragbench-{newest}-questions-{day}.csv",
        f"ragbench-{newest}-{day}.json",
    ]
    for name in expected:
        assert name in names, sorted(names)
        assert len(names[name]) > 100
    assert names[f"ragbench-comparison-{day}.md"].startswith(b"| Pipeline | Run | MRR |")
    assert b'"per_question"' in names[f"ragbench-{newest}-{day}.json"]
