"""Results page: seed matrix and stability for a finished (or in-progress) run.

Data sources
------------
* **Option 2 queue** — ``GET /experiments`` then ``GET /experiments/{uuid}``
  (Azure ``experiments`` / ``experiment_jobs`` tables).
* **Legacy sync** — ``GET /experiment`` id list + ``GET /experiments/{id}/jobs``
  (older ``job_results`` rows).

If status is ``queued`` / ``running`` with no jobs yet, the agent has not
posted results — click Refresh after the agent runs.
"""

from __future__ import annotations

import pandas as pd
import requests
import streamlit as st

from dashboard.api import API_URL, get_json
from src.results import ExperimentResult, job_id

st.title("Results")
st.caption(f"API: `{API_URL}`")

try:
    experiment = get_json("/experiments")
except requests.ConnectionError:
    st.error("The API is not running.")
    st.stop()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

experiment_rows = experiment.get("experiments") or []

# Legacy sync ids (e.g. dummy-linear-…) if any still exist in the DB.
legacy_ids: list[str] = []
try:
    legacy = get_json("/experiment")
    legacy_ids = list(legacy.get("experiments") or [])
except RuntimeError:
    legacy_ids = []

if not experiment_rows and not legacy_ids:
    st.info("No results yet. Queue or run an experiment on the Runner page.")
    st.stop()

# Build selectbox labels → (kind, experiment_id)
labels: list[str] = []
label_to_ref: dict[str, str] = {}
experiment_id: str | None = None

for row in experiment_rows:
    exp_id = row["experiment_id"]
    status = row.get("status", "?")
    experiment_id = exp_id

if st.button("Refresh"):
    st.rerun()

jobs: list[dict] = []
status = None
stop_info = None

try:
    detail = get_json(f"/experiments/{experiment_id}")
except RuntimeError as error:
    st.error(str(error))
    st.stop()
result = ExperimentResult.from_detail(detail)
progress = result.progress

c1, c2 = st.columns(2)
c1.metric("Status", result.status or "unknown")
c2.metric("Jobs", f"{progress['completed']}/{progress['total']}")
if detail.get("stop_info"):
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
