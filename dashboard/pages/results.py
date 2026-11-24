import pandas as pd
import streamlit as st

from dashboard import api
from src.results import ExperimentResult

# Developer mode is kept in the session, so it stays on across reruns until toggled off
is_developer = st.session_state.get("is_developer", False)

# Toolbar
with st.container(
    horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
):
    st.title("Results", width="content")
    with st.container(horizontal=True, width="content"):
        cancel_button_slot = st.empty()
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

# Get result
try:
    detail = api.get_experiment(experiment_id)
except RuntimeError as error:
    st.error(str(error))
    st.stop()

result = ExperimentResult.from_detail(detail)
progress = result.progress

# Status
status = result.status or "unknown"
color = {
    "running": "blue",
    "completed": "green",
    "failed": "red",
    "cancelled": "orange",
}

# Badges (info about the experiment run)
with st.container(horizontal=True):
    st.badge(status.capitalize(), color=color.get(status, "gray"))
    st.badge(
        f"{progress['completed']} of {progress['total']} jobs done",
        color=color.get(status, "gray"),
    )

if is_developer and detail.get("stop_info"):
    st.caption(f"stop_info: `{detail['stop_info']}`")

if not result.metrics:
    if status in ("queued", "running"):
        st.info("No seed results yet. Refresh once the agent has posted some.")
    st.stop()

# Cancel button in the toolbar, only while the experiment can still be cancelled
if status in ("queued", "running"):
    with cancel_button_slot:
        if st.button(
            "Cancel",
            key="cancel",
            icon=":material/cancel:",
            type="primary",
            help="Cancel experiment",
        ):
            try:
                api.cancel_experiment(experiment_id)
            except RuntimeError as error:
                st.toast(str(error))
            else:
                st.rerun()

# Seed matrix
st.subheader("Seed matrix")
metric = st.selectbox("Metric", result.metrics)  # Metric selector
matrix = pd.DataFrame.from_dict(result.matrix(metric), orient="index")
matrix.index.name = "checkpoint" if detail.get("mode") == "evaluate" else "train seed"
st.dataframe(matrix)


# Stability metrics
st.subheader("Stability")

summary = result.stability()[metric]
if summary["stable"] is None:
    stable = "—"
elif summary["stable"]:
    stable = "Yes"
else:
    stable = "No"

mean_col, std_col, spread_col, stable_col = st.columns(4)
mean_col.metric("Mean", summary.get("mean"), format="%.4f", border=True)
std_col.metric("Std", summary.get("std"), format="%.4f", border=True)
spread_col.metric("Spread", summary.get("spread"), format="%.4f", border=True)
stable_col.metric("Stable", stable, border=True, help="Stability needs 2 or more seeds")
