"""Runs: every stored run, filterable by corpus; tick runs to compare them."""

import streamlit as st

from ragbench.analysis import runs_csv, runs_frame
from ragbench.ui.common import load_runs, settings, show_load_errors, today

st.title("Runs")
scan = load_runs()
show_load_errors(scan)

if not scan.runs:
    st.info(
        f"There are no runs in {settings().runs_dir} yet. A run evaluates one config (chunker, "
        "retriever, optional reranker) on one corpus and stores its metrics. Create the first run "
        "on the New run page, or from a terminal in the project folder:"
    )
    st.code("ragbench run configs/bm25_section_1000.yaml", language="bash")
    st.page_link("pages/new_run.py", label="Go to New run")
    st.stop()

df = runs_frame(scan.runs)
corpora = sorted(df["corpus"].unique())
chosen = st.multiselect("Corpus", corpora, default=corpora, help="Show runs made on these corpora.")
view = df[df["corpus"].isin(chosen)].reset_index(drop=True)

selected = set(st.session_state.get("selected_runs", []))
view.insert(0, "compare", view["run_id"].isin(selected))
shown = ["compare", "run_id", "short_label", "corpus", "mrr"] + [
    c for c in view.columns if c.startswith(("hit@", "recall@", "ndcg@"))
] + ["latency_mean_ms", "n_chunks", "index_mib", "started_at"]

st.caption(
    f"{len(view)} runs. Tick runs to compare them on the Compare page (2 to 12 runs on the same corpus). "
    "Metrics are means over the corpus questions; latency is the mean search time per question in ms; "
    "index size is in MiB."
)
edited = st.data_editor(
    view[shown],
    hide_index=True,
    width="stretch",
    disabled=[c for c in shown if c != "compare"],
    column_config={
        "compare": st.column_config.CheckboxColumn("Compare", help="Select this run for the Compare page"),
        "short_label": "Pipeline",
        "latency_mean_ms": st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
        "index_mib": st.column_config.NumberColumn("Index (MiB)", format="%.2f"),
        "n_chunks": "Chunks",
        "mrr": st.column_config.NumberColumn("MRR", format="%.3f"),
        **{c: st.column_config.NumberColumn(c, format="%.3f") for c in shown if "@" in c},
    },
    key="runs_editor",
)
ticked = edited.loc[edited["compare"], "run_id"].tolist()
hidden = [r for r in selected if r not in set(view["run_id"])]  # selected runs filtered out of view
st.session_state["selected_runs"] = hidden + ticked

c1, c2 = st.columns([1, 3])
with c1:
    n = len(st.session_state["selected_runs"])
    if st.button(f"Compare {n} selected runs", disabled=n < 2):
        st.switch_page("pages/compare.py")
with c2:
    st.download_button(
        "Download runs table (CSV)",
        runs_csv(df[df["corpus"].isin(chosen)]),
        file_name=f"ragbench-runs-{today()}.csv",
        mime="text/csv",
    )

with st.expander("All columns"):
    st.dataframe(view.drop(columns=["compare"]), hide_index=True, width="stretch")
