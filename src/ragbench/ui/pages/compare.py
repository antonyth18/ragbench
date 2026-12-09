"""Compare: metrics, recall curves, quality vs cost, question types and a paired test for 2-12 runs."""

import altair as alt
import pandas as pd
import streamlit as st

from ragbench.analysis import (
    by_type_table,
    compare_runs,
    comparison_markdown,
    metric_names,
    question_diff,
    runs_csv,
    runs_frame,
)
from ragbench.ui.common import load_runs, run_labels, run_option, show_load_errors, today

st.title("Compare")
scan = load_runs()
show_load_errors(scan)
by_id = {r["meta"]["run_id"]: r for r in scan.runs}

if len(scan.runs) < 2:
    st.info("Comparing needs at least two runs. Create runs on the New run page.")
    st.page_link("pages/new_run.py", label="Go to New run")
    st.stop()

default = [rid for rid in st.session_state.get("selected_runs", []) if rid in by_id]
picked = st.multiselect(
    "Runs to compare (2 to 12)",
    list(by_id),
    default=default,
    format_func=lambda rid: run_option(by_id[rid]),
    max_selections=12,
)
st.session_state["selected_runs"] = picked
if len(picked) < 2:
    st.info("Select at least two runs, here or by ticking them on the Runs page.")
    st.stop()

# Only runs on the same corpus data can be compared question by question.
groups: dict[tuple, list[str]] = {}
for rid in picked:
    meta = by_id[rid]["meta"]
    groups.setdefault((meta.get("corpus_name", ""), meta.get("data_hash", "")), []).append(rid)
if len(groups) > 1:
    names = "; ".join(f"corpus {c} (data hash {h}): {len(ids)} runs" for (c, h), ids in groups.items())
    st.warning(
        "The selected runs were made on different corpora or different versions of the corpus data, "
        f"so they cannot all be compared: {names}. Only runs on the corpus data chosen below are compared."
    )
    key = st.selectbox(
        "Corpus data to compare",
        list(groups),
        format_func=lambda k: f"{k[0]} (data hash {k[1]}, {len(groups[k])} runs)",
    )
else:
    key = next(iter(groups))
ids = groups[key]
if len(ids) < 2:
    st.info("Only one selected run uses this corpus data. Select another run on the same corpus.")
    st.stop()

runs = [by_id[rid] for rid in ids]
labels = run_labels(runs)
df = runs_frame(runs)
df["label"] = df["run_id"].map(labels)
st.caption(f"Corpus {key[0]}, data hash {key[1]}, {len(runs)} runs, "
           f"{runs[0]['metrics']['overall']['n_questions']} questions.")

common = sorted(set.intersection(*(set(metric_names(r["metrics"]["overall"])) for r in runs)),
                key=list(df.columns).index)
metric = st.selectbox("Metric", common, index=common.index("mrr") if "mrr" in common else 0,
                      help="mrr: mean reciprocal rank of the first relevant retrieved chunk. hit@k: share of "
                           "questions with a relevant chunk in the top k. recall@k: share of gold passages found "
                           "in the top k. ndcg@k: rank-weighted recall.")

# --- 1. bar chart -------------------------------------------------------------------
st.subheader(f"{metric} per run")
bars = (
    alt.Chart(df, title=f"{metric} per run")
    .mark_bar()
    .encode(
        x=alt.X(f"{metric}:Q", title=f"{metric} (mean over questions, 0 to 1)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("label:N", title="Run (pipeline)", sort="-x"),
        tooltip=["run_id", "label", alt.Tooltip(f"{metric}:Q", format=".3f")],
    )
)
st.altair_chart(bars, width="stretch")
st.caption(f"Longer bars are better. Each bar is the mean {metric} over all questions of the corpus.")

# --- 2. recall@k curves ---------------------------------------------------------------
recall_cols = [c for c in df.columns if c.startswith("recall@")]
if recall_cols:
    st.subheader("recall@k curves")
    curves = df.melt(id_vars=["label"], value_vars=recall_cols, var_name="metric", value_name="recall")
    curves["k"] = curves["metric"].str.split("@").str[1].astype(int)
    curves = curves.dropna()
    line = (
        alt.Chart(curves, title="recall@k by k")
        .mark_line(point=True)
        .encode(
            x=alt.X("k:Q", title="k (number of retrieved chunks considered)", scale=alt.Scale(zero=False)),
            y=alt.Y("recall:Q", title="recall@k (share of gold passages found, 0 to 1)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("label:N", title="Run"),
            tooltip=["label", "k", alt.Tooltip("recall:Q", format=".3f")],
        )
    )
    st.altair_chart(line, width="stretch")
    st.caption("Higher lines are better. A line that rises steeply finds gold passages lower in the ranking.")

# --- 3. quality vs cost -----------------------------------------------------------------
st.subheader("Quality and cost")
scatter = (
    alt.Chart(df, title=f"{metric} against mean search latency")
    .mark_circle(opacity=0.8)
    .encode(
        x=alt.X("latency_mean_ms:Q", title="Mean search latency per question (ms, log scale)", scale=alt.Scale(type="log")),
        y=alt.Y(f"{metric}:Q", title=f"{metric} (0 to 1)", scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("index_mib:Q", title="Index size (MiB)"),
        color=alt.Color("label:N", title="Run"),
        tooltip=[
            "run_id", "label", "chunker", "chunk_size", "retriever", "retriever_model", "reranker",
            alt.Tooltip(f"{metric}:Q", format=".3f"),
            alt.Tooltip("latency_mean_ms:Q", title="latency (ms)", format=".2f"),
            alt.Tooltip("index_mib:Q", title="index (MiB)", format=".2f"),
            "n_chunks",
        ],
    )
)
st.altair_chart(scatter, width="stretch")
st.caption("Up and to the left is better: higher quality at lower latency. Larger circles have larger indexes.")

# --- 4. per question type -------------------------------------------------------------------
st.subheader("By question type")
bt = by_type_table(runs)
if not bt.empty and metric in bt.columns:
    bt["label"] = bt["run_id"].map(labels)
    base = alt.Chart(bt, title=f"{metric} by question type").encode(
        x=alt.X("type:N", title="Question type"),
        y=alt.Y("label:N", title="Run (pipeline)"),
    )
    heat = base.mark_rect().encode(
        color=alt.Color(f"{metric}:Q", title=f"{metric} (0 to 1)", scale=alt.Scale(domain=[0, 1], scheme="blues")),
        tooltip=["label", "type", "n", alt.Tooltip(f"{metric}:Q", format=".3f")],
    )
    text = base.mark_text().encode(text=alt.Text(f"{metric}:Q", format=".2f"))
    st.altair_chart(heat + text, width="stretch")
    st.caption(f"Each cell is the mean {metric} of one run on one question type; darker is better. "
               "The number of questions per type is in the table below.")
    table = bt.pivot_table(index="label", columns="type", values=metric)
    n_per_type = bt.groupby("type")["n"].first()
    table.columns = [f"{t} (n={n_per_type[t]})" for t in table.columns]
    st.dataframe(table.style.format("{:.3f}"), width="stretch")

# --- 5. pairwise -------------------------------------------------------------------------------
st.subheader("Two runs, question by question")
c1, c2 = st.columns(2)
a_id = c1.selectbox("Run A (baseline)", ids, index=0, format_func=lambda r: labels[r], key="pair_a")
b_id = c2.selectbox("Run B", ids, index=1, format_func=lambda r: labels[r], key="pair_b")
if a_id == b_id:
    st.info("Pick two different runs.")
else:
    cmp = compare_runs(by_id[a_id], by_id[b_id], metric)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{metric}, run A", f"{cmp.mean_a:.3f}")
    m2.metric(f"{metric}, run B", f"{cmp.mean_b:.3f}")
    m3.metric("Difference B − A", f"{cmp.mean_diff:+.3f}")
    m4.metric("95% confidence interval", f"[{cmp.ci_low:+.3f}, {cmp.ci_high:+.3f}]")
    st.markdown(
        f"**Verdict: {cmp.verdict}.** B is better on {cmp.b_better} questions, A is better on {cmp.a_better}, "
        f"and they tie on {cmp.tied} (of {cmp.n_questions})."
    )
    st.caption(
        "The interval comes from a paired bootstrap over questions (10,000 resamples, fixed seed). "
        "If it does not include 0, the difference is unlikely to be chance on this question set."
    )
    diff = question_diff(by_id[a_id], by_id[b_id], metric)
    st.dataframe(
        diff.rename(columns={"a": f"{metric} A", "b": f"{metric} B", "diff": "B − A"}),
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in (f"{metric} A", f"{metric} B", "B − A")},
    )
    st.caption("Questions where B loses to A are listed first. Open a question on the Questions page "
               "to see the retrieved chunks of both runs.")

# --- exports ---------------------------------------------------------------------------------
st.subheader("Export")
e1, e2 = st.columns(2)
e1.download_button(
    "Comparison table (Markdown)",
    comparison_markdown(runs),
    file_name=f"ragbench-comparison-{today()}.md",
    mime="text/markdown",
)
e2.download_button(
    "Compared runs (CSV)",
    runs_csv(df.drop(columns=["label"])),
    file_name=f"ragbench-comparison-{today()}.csv",
    mime="text/csv",
)
