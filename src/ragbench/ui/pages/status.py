"""Status: software versions, devices, runs folder, cache and corpora."""

from importlib import metadata

import pandas as pd
import streamlit as st

from ragbench import __version__
from ragbench.cache import cache_summary, clear_cache
from ragbench.ui.common import corpus_status, find_corpora, load_runs, settings

S = settings()
st.title("Status")

# --- software -----------------------------------------------------------------------------------
st.subheader("Software")
packages = ["numpy", "pandas", "pydantic", "rank-bm25", "sentence-transformers", "transformers", "torch",
            "streamlit", "altair"]


def version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


st.dataframe(
    pd.DataFrame([{"package": "ragbench", "version": __version__}] + [{"package": p, "version": version(p)} for p in packages]),
    hide_index=True,
)


@st.cache_resource(show_spinner="Checking devices (imports torch)")
def devices() -> dict:
    try:
        import torch
    except ImportError:
        return {}
    return {
        "cpu": True,
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }


st.subheader("Devices for dense models and rerankers")
if st.toggle("Check which devices torch can use", help="Imports torch, which takes a few seconds the first time."):
    dev = devices()
    if not dev:
        st.warning("torch is not installed, so dense, hybrid and reranker configs cannot run.")
    else:
        st.dataframe(pd.DataFrame([{"device": d, "available": "yes" if ok else "no"} for d, ok in dev.items()]), hide_index=True)
        st.caption("Set `device` in a config's retriever or reranker to one of the available devices.")

# --- runs -----------------------------------------------------------------------------------------
st.subheader("Runs")
scan = load_runs()
st.markdown(f"Runs folder: `{S.runs_dir.resolve()}`  \n{len(scan.runs)} runs"
            + (f", {len(scan.errors)} run folders could not be read (see the Runs page)." if scan.errors else "."))

# --- cache ----------------------------------------------------------------------------------------
st.subheader("Cache")
summary = cache_summary(S.cache_dir)
st.markdown(f"Cache folder: `{S.cache_dir.resolve()}`")
if not summary:
    st.caption("The cache is empty.")
else:
    st.dataframe(
        pd.DataFrame([{"kind": k, "entries": v["entries"], "size (MiB)": round(v["bytes"] / 1024 / 1024, 2)} for k, v in summary.items()]),
        hide_index=True,
    )
    st.caption("BM25 indexes and chunk embeddings are reused by later runs with the same chunks and settings.")
    n = sum(v["entries"] for v in summary.values())
    if st.button("Clear cache"):
        st.session_state["confirm_clear"] = True
    if st.session_state.get("confirm_clear"):
        st.warning(f"Delete all {n} cache entries? The next runs rebuild them, which can take minutes for embeddings.")
        c1, c2 = st.columns(2)
        if c1.button("Yes, delete the cache", type="primary"):
            removed = clear_cache(S.cache_dir)
            st.session_state["confirm_clear"] = False
            st.success(f"Removed {removed} cache entries.")
            st.rerun()
        if c2.button("Cancel"):
            st.session_state["confirm_clear"] = False
            st.rerun()

# --- corpora ----------------------------------------------------------------------------------------
st.subheader("Corpora")
corpora = find_corpora(S.corpora_dir)
if not corpora:
    st.caption(f"No corpus found in {S.corpora_dir}.")
for path in corpora:
    s = corpus_status(path)
    if s["ok"]:
        st.markdown(f"✓ **{path.name}**: valid, {s['documents']} documents, {s['questions']} questions, data hash {s['data_hash']}")
    else:
        st.markdown(f"✗ **{path.name}**: not valid")
        st.error(s["error"])
