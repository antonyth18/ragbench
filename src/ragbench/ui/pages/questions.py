"""Questions: one run's results question by question, with gold passages and retrieved chunks."""

import pandas as pd
import streamlit as st

from ragbench.analysis import per_question_csv, per_question_table, run_json, short_label
from ragbench.ui.common import highlight_html, load_runs, run_option, show_load_errors, today

st.title("Questions")
scan = load_runs()
show_load_errors(scan)
if not scan.runs:
    st.info("There are no runs yet. Create one on the New run page.")
    st.page_link("pages/new_run.py", label="Go to New run")
    st.stop()

by_id = {r["meta"]["run_id"]: r for r in scan.runs}
ids = list(by_id)  # newest first
if st.session_state.get("questions_run") not in by_id:
    st.session_state["questions_run"] = ids[0]
run_id = st.selectbox("Run", ids, format_func=lambda r: run_option(by_id[r]), key="questions_run")
run = by_id[run_id]
k_values = run["config"].k_values
rows = {q["id"]: q for q in run["per_question"]}
table = per_question_table(run)

# --- filters -------------------------------------------------------------------------------
c1, c2, c3 = st.columns([1, 1, 2])
k = c1.selectbox("k", k_values, index=len(k_values) - 1, help="Number of top retrieved chunks the outcome filter looks at.")
types = sorted(table["type"].unique())
chosen_types = c2.multiselect("Question type", types, default=types)
search = c3.text_input("Search question text", placeholder="for example: appeal")
outcomes = ["all questions", "found in top 1", f"found in top {k}", f"not found in top {k}"]
outcome = st.radio("Outcome", outcomes, horizontal=True, key="questions_outcome",
                   help="Found means at least one retrieved chunk is relevant to a gold passage.")

rank = table["first_relevant_rank"]
mask = table["type"].isin(chosen_types)
if search.strip():
    mask &= table["question"].str.contains(search.strip(), case=False, regex=False)
if outcome == outcomes[1]:
    mask &= rank.eq(1).fillna(False)
elif outcome == outcomes[2]:
    mask &= rank.le(k).fillna(False)
elif outcome == outcomes[3]:
    mask &= ~rank.le(k).fillna(False)
view = table[mask].reset_index(drop=True)

recall_col = f"recall@{k}"
st.caption(f"{len(view)} of {len(table)} questions. Rank is the rank of the first relevant retrieved chunk "
           f"(empty if none was retrieved); latency is the search time in ms.")
st.dataframe(
    view[["id", "type", "question", "first_relevant_rank", recall_col, "latency_ms"]],
    hide_index=True,
    width="stretch",
    column_config={
        "first_relevant_rank": "Rank of first relevant",
        recall_col: st.column_config.NumberColumn(recall_col, format="%.2f"),
        "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.2f"),
    },
)

e1, e2 = st.columns(2)
e1.download_button("Per-question results (CSV)", per_question_csv(run),
                   file_name=f"ragbench-{run_id}-questions-{today()}.csv", mime="text/csv")
e2.download_button("Whole run (JSON)", run_json(run),
                   file_name=f"ragbench-{run_id}-{today()}.json", mime="application/json")

if view.empty:
    st.info("No question matches these filters.")
    st.stop()

# --- question picker with previous / next ---------------------------------------------------
qids = view["id"].tolist()
if st.session_state.get("questions_pick") not in qids:
    st.session_state["questions_pick"] = qids[0]


def _step(delta: int) -> None:
    i = qids.index(st.session_state["questions_pick"])
    st.session_state["questions_pick"] = qids[(i + delta) % len(qids)]


st.divider()
p1, p2, p3 = st.columns([1, 6, 1])
p1.button("Previous", on_click=_step, args=(-1,), width="stretch")
p3.button("Next", on_click=_step, args=(1,), width="stretch")
qid = p2.selectbox("Question", qids, key="questions_pick",
                   format_func=lambda q: f"{q}: {rows[q]['question']}", label_visibility="collapsed")
q = rows[qid]
st.caption(f"Question {qids.index(qid) + 1} of {len(qids)} in the filtered list.")

st.subheader(f"{qid} ({q['type']})")
st.markdown(f"> {q['question']}")
for n, g in enumerate(q["gold"], start=1):
    st.markdown(f"**Gold passage {n}**: {g['doc_id']}, characters {g['start']}–{g['end']}")
    st.html(highlight_html(g["text"], 0, len(g["text"]), "_none_", []))


def relevance_text(hits: list[int]) -> str:
    if not hits:
        return "✗ not relevant"
    return "✓ relevant to gold passage " + ", ".join(str(h + 1) for h in hits)


def show_results(run: dict, q: dict, limit: int | None = None, compact: bool = False) -> None:
    retrieved = q["retrieved"][:limit] if limit else q["retrieved"]
    if not any(r["gold_hits"] for r in q["retrieved"]):
        gold_docs = {g["doc_id"] for g in q["gold"]}
        same_doc = sum(1 for r in q["retrieved"] if r["doc_id"] in gold_docs)
        st.warning(f"No retrieved chunk is relevant. The gold passage is in {', '.join(sorted(gold_docs))}; "
                   f"{same_doc} of the {len(q['retrieved'])} retrieved chunks come from that document.")
    for r in retrieved:
        label = r.get("label") or "no section label"
        title = (f"Rank {r['rank']} · {relevance_text(r['gold_hits'])} · score {r['score']:.4f} · "
                 f"{r['doc_id']} · {label} · characters {r['start']}–{r['end']}")
        with st.expander(title, expanded=bool(r["gold_hits"]) and not compact):
            st.html(highlight_html(r["text"], r["start"], r["end"], r["doc_id"], q["gold"]))


st.subheader("Retrieved chunks")
st.caption("In rank order. ✓ marks a chunk relevant to a gold passage; highlighted characters overlap a gold passage.")
show_results(run, q)

# --- side by side with another run ---------------------------------------------------------------
st.subheader("Compare with another run")
same = [rid for rid in ids if rid != run_id and by_id[rid]["meta"].get("data_hash") == run["meta"].get("data_hash")]
if not same:
    st.caption("No other run was made on the same corpus data.")
else:
    other_id = st.selectbox("Other run", ["none"] + same,
                            format_func=lambda r: "none" if r == "none" else run_option(by_id[r]), key="questions_other")
    if other_id != "none":
        other = by_id[other_id]
        oq = next((x for x in other["per_question"] if x["id"] == qid), None)
        top = min(5, k)
        left, right = st.columns(2)
        for col, r, rq in ((left, run, q), (right, other, oq)):
            with col:
                st.markdown(f"**{short_label(r)}**  \n{r['meta']['run_id']}")
                if rq is None:
                    st.error("This run has no result for this question.")
                    continue
                first = next((x["rank"] for x in rq["retrieved"] if x["gold_hits"]), None)
                st.caption(f"First relevant chunk at rank {first}." if first else "No relevant chunk retrieved.")
                show_results(r, rq, limit=top, compact=True)
        st.caption(f"Top {top} retrieved chunks of each run for the same question.")
