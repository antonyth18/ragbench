"""Entry point of the ragbench dashboard: `ragbench ui` runs `streamlit run` on this file."""

import streamlit as st

st.set_page_config(page_title="ragbench", layout="wide")

pages = [
    st.Page("pages/runs.py", title="Runs", default=True),
    st.Page("pages/compare.py", title="Compare"),
    st.Page("pages/questions.py", title="Questions"),
    st.Page("pages/new_run.py", title="New run"),
    st.Page("pages/status.py", title="Status"),
]
st.navigation(pages).run()
