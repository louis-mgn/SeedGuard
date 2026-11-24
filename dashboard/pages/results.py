import pandas as pd
import streamlit as st

from dashboard import api
from src.results import ExperimentResult, job_id

# Developer mode is kept in the session, so it stays on across reruns until toggled off
is_developer = st.session_state.get("is_developer", False)

# Toolbar
with st.container(
    horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
):
    st.title("Results", width="content")
    with st.container(horizontal=True, width="content"):
        if st.button(
            "",
            icon=":material/terminal:",
            help="Developer info",
            type="primary" if is_developer else "secondary",
        ):
            st.session_state["is_developer"] = not is_developer
            st.rerun()
        if st.button("", icon=":material/refresh:"):
            st.rerun()

# Get the results
try:
    experiment_rows = api.list_experiments()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

if not experiment_rows:
    st.info("No results yet. Queue an experiment on the Runner page.")
    st.stop()

# Results selector
labels = [
    f"{row['experiment_id'][:8]}  ·  {row.get('status', '?')}  ·  {str(row.get('created_at', ''))[:16]}"
    for row in experiment_rows
]
experiment_id = experiment_rows[labels.index(st.selectbox("Experiment", labels))][
    "experiment_id"
]
jobs: list[dict] = []
status = None
stop_info = None

try:
    detail = api.get_experiment(experiment_id)
except RuntimeError as error:
    st.error(str(error))
    st.stop()
result = ExperimentResult.from_detail(detail)
progress = result.progress

c1, c2 = st.columns(2)
c1.metric("Status", result.status or "unknown")
c2.metric("Jobs", f"{progress['completed']}/{progress['total']}")

if is_developer and detail.get("stop_info"):
    st.caption(f"stop_info: `{detail['stop_info']}`")

if result.status in {"queued", "running"} and not result.jobs:
    st.info(
        "Waiting for the agent to lease this experiment and post seed results. "
        "Click Refresh after the agent runs."
    )
    st.stop()

if result.failed:
    st.warning(f"These jobs failed: {[job_id(job) for job in result.failed]}")

if not result.metrics:
    st.info("No completed jobs with metrics yet.")
    st.stop()

metric = st.selectbox("Metric", result.metrics)

st.subheader("Seed matrix")
matrix = pd.DataFrame.from_dict(result.matrix(metric), orient="index")
matrix.index.name = "checkpoint" if detail.get("mode") == "evaluate" else "train seed"
st.dataframe(matrix)

st.subheader("Stability")
summary = result.stability()[metric]
cells = st.columns(4)
for cell, label, key in zip(
    cells, ("Mean", "Std", "Spread"), ("mean", "std", "spread")
):
    value = summary.get(key)
    cell.metric(label, "n/a" if value is None else f"{value:.4f}")
cells[3].metric("Stable", {True: "yes", False: "no"}.get(summary["stable"], "n/a"))
