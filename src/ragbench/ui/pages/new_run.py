"""New run: pick a corpus, build a config from a form (or pick config files), save it and run it."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import streamlit as st
import yaml

from ragbench.config import ConfigError, load_config, parse_config
from ragbench.corpus import CorpusError
from ragbench.models import ModelError
from ragbench.runner import run_experiment
from ragbench.ui.common import corpus_status, find_corpora, open_run_buttons, settings
from ragbench.ui.forms import CHUNKERS, MODEL_SUGGESTIONS, RETRIEVERS, model_fields, parse_k_values
from ragbench.config import RerankerConfig

log = logging.getLogger("ragbench.ui")
S = settings()

st.title("New run")

# --- corpus -----------------------------------------------------------------------------------
st.subheader("1. Corpus")
st.caption(
    f"Corpora are folders under {S.corpora_dir}: corpus.yaml (name, description, source), docs/*.txt "
    "(one document per file) and questions.jsonl (one question per line). Add a folder there and it "
    "appears in this list; no code changes are needed."
)
corpora = find_corpora(S.corpora_dir)
if not corpora:
    st.warning(f"No corpus found in {S.corpora_dir}. Create a folder with docs/ and questions.jsonl there.")
    st.stop()
corpus_dir = st.selectbox("Corpus", corpora, format_func=lambda p: p.name)
status = corpus_status(corpus_dir)
if status["ok"]:
    types = ", ".join(f"{t} {n}" for t, n in status["types"].items())
    st.success(f"Corpus '{status['name']}' is valid: {status['documents']} documents, "
               f"{status['questions']} questions ({types}).")
else:
    st.error("This corpus has problems; fix them before running:\n\n" + status["error"])
corpus_path = (
    f"corpora/{corpus_dir.name}" if S.root.resolve() == Path.cwd().resolve() else str(corpus_dir)
)

# --- config form -------------------------------------------------------------------------------
st.subheader("2. Config")
form, preview = st.columns([3, 2])
errors: list[str] = []
with form:
    name = st.text_input("Run name", value="my-run", help="Also the file name when the config is saved.")
    st.markdown("**Chunker**")
    ch_type = st.selectbox("Chunker type", list(CHUNKERS), index=2, key="chunker.type")
    chunker = {"type": ch_type, **model_fields(CHUNKERS[ch_type], f"chunker.{ch_type}")}
    st.markdown("**Retriever**")
    rt_type = st.selectbox("Retriever type", list(RETRIEVERS), key="retriever.type")
    retriever = {"type": rt_type, **model_fields(RETRIEVERS[rt_type], f"retriever.{rt_type}", MODEL_SUGGESTIONS["embedding"])}
    use_reranker = st.checkbox("Rerank with a cross-encoder", key="reranker.on")
    reranker = model_fields(RerankerConfig, "reranker", MODEL_SUGGESTIONS["cross-encoder"]) if use_reranker else None
    st.markdown("**Evaluation**")
    k_text = st.text_input("k values", value="1, 3, 5, 10", help="Ranks at which hit@k, recall@k and nDCG@k are reported.")
    min_overlap = st.number_input("min_overlap", value=0.5, step=0.05, format="%.2f",
                                  help="Share of the gold passage or of the chunk that must overlap for a retrieved chunk to count as relevant.")
    seed = int(st.number_input("seed", value=0, step=1))

k_values, k_error = parse_k_values(k_text)
if k_error:
    errors.append(f"k_values: {k_error}")
raw = {
    "name": name,
    "corpus": corpus_path,
    "chunker": chunker,
    "retriever": retriever,
    **({"reranker": reranker} if reranker is not None else {}),
    "relevance": {"min_overlap": float(min_overlap)},
    "k_values": k_values or [],
    "seed": seed,
}
cfg = None
if not k_error:
    try:
        cfg = parse_config(raw, source="This config")
    except ConfigError as exc:
        errors.extend(line.strip(" -") for line in str(exc).splitlines()[1:])
if errors:
    cfg = None

with preview:
    st.markdown("**YAML preview**")
    st.code(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), language="yaml")
    if errors:
        st.error("This config is not valid:\n\n" + "\n".join(f"- {e}" for e in errors))
    else:
        st.success("This config is valid." + (" It loads a model; the first use downloads it." if cfg.uses_models else ""))


# --- running ------------------------------------------------------------------------------------
class _UIFormatter(logging.Formatter):
    """Log lines for the page: message only, tracebacks stay in the terminal log."""

    def formatException(self, ei) -> str:  # noqa: N802 - logging API
        return ""

    def format(self, record: logging.LogRecord) -> str:
        record.exc_text = None
        return f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} {record.getMessage()}"


class _PageHandler(logging.Handler):
    def __init__(self, placeholder):
        super().__init__(logging.INFO)
        self.lines: list[str] = []
        self.placeholder = placeholder
        self.setFormatter(_UIFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))
        self.placeholder.code("\n".join(self.lines[-40:]), language="text")


def run_one(config, label: str) -> str | None:
    """Run one config with a live log; returns the run id, or None after showing the error."""
    with st.status(f"Running {label}", expanded=True) as box:
        handler = _PageHandler(st.empty())
        logger = logging.getLogger("ragbench")
        old_level = logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            path = run_experiment(config, S.runs_dir, S.cache_dir)
        except (ConfigError, CorpusError, ModelError) as exc:
            box.update(label=f"{label} failed", state="error")
            st.error(str(exc))
            return None
        except Exception as exc:  # noqa: BLE001 - shown in plain words, traceback to the log
            log.exception("Run of %s failed", label)
            box.update(label=f"{label} failed", state="error")
            st.error(f"The run failed: {type(exc).__name__}: {exc}. The full traceback is in the terminal log.")
            return None
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
        box.update(label=f"{label} finished: run {path.name}", state="complete", expanded=False)
        return path.name


def show_finished(run_ids: list[str]) -> None:
    for rid in run_ids:
        st.markdown(f"Run **{rid}** is stored.")
        open_run_buttons(rid, key=f"open-{rid}")


st.subheader("3. Save and run")
safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "config"
target = S.configs_dir / f"{safe_name}.yaml"
overwrite = False
if target.exists():
    overwrite = st.checkbox(f"Overwrite the existing {target.name}", key="overwrite")
b1, b2 = st.columns(2)
if b1.button("Save config", disabled=cfg is None):
    if target.exists() and not overwrite:
        st.warning(f"{target} already exists. Tick 'Overwrite' to replace it, or change the run name.")
    else:
        S.configs_dir.mkdir(parents=True, exist_ok=True)
        target.write_text(
            f"# Saved from the ragbench dashboard.\n{yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)}",
            encoding="utf-8",
        )
        st.success(f"Saved {target}.")
if b2.button("Run", type="primary", disabled=cfg is None):
    rid = run_one(cfg, cfg.name)
    if rid:
        st.session_state["new_run_ids"] = [rid]

# --- several config files -------------------------------------------------------------------------
st.subheader("Run config files")
files = sorted(S.configs_dir.glob("*.yaml")) if S.configs_dir.is_dir() else []
if not files:
    st.caption(f"No config files in {S.configs_dir}.")
else:
    chosen = st.multiselect("Config files, run one after another", files, format_func=lambda p: p.name)
    if st.button("Run selected configs", disabled=not chosen):
        done = []
        for f in chosen:
            try:
                c = load_config(f)
            except ConfigError as exc:
                st.error(str(exc))
                continue
            rid = run_one(c, f.name)
            if rid:
                done.append(rid)
        st.session_state["new_run_ids"] = done

if st.session_state.get("new_run_ids"):
    st.subheader("Finished runs")
    show_finished(st.session_state["new_run_ids"])
