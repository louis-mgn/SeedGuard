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
from src.stats.stability import summarize

st.title("Results")
st.caption(f"API: `{API_URL}`")

try:
    option2 = get_json("/experiments")
except requests.ConnectionError:
    st.error("The API is not running.")
    st.stop()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

option2_rows = option2.get("experiments") or []

# Legacy sync ids (e.g. dummy-linear-…) if any still exist in the DB.
legacy_ids: list[str] = []
try:
    legacy = get_json("/experiment")
    legacy_ids = list(legacy.get("experiments") or [])
except RuntimeError:
    legacy_ids = []

if not option2_rows and not legacy_ids:
    st.info("No results yet. Queue or run an experiment on the Runner page.")
    st.stop()

# Build selectbox labels → (kind, experiment_id)
labels: list[str] = []
label_to_ref: dict[str, tuple[str, str]] = {}

for row in option2_rows:
    exp_id = row["experiment_id"]
    status = row.get("status", "?")
    label = f"{exp_id[:8]}… ({status}) [queue]"
    labels.append(label)
    label_to_ref[label] = ("option2", exp_id)

for exp_id in legacy_ids:
    label = f"{exp_id} [sync]"
    labels.append(label)
    label_to_ref[label] = ("legacy", exp_id)

choice = st.selectbox("Experiment", labels)
kind, experiment_id = label_to_ref[choice]

if st.button("Refresh"):
    st.rerun()

jobs: list[dict] = []
status = None
stop_info = None

if kind == "option2":
    try:
        detail = get_json(f"/experiments/{experiment_id}")
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    status = detail.get("status")
    stop_info = detail.get("stop_info")
    # Each Option 2 job row wraps the runner JSON in ``result``.
    raw_jobs = detail.get("jobs") or []
    jobs = []
    for job in raw_jobs:
        if isinstance(job.get("result"), dict):
            merged = {
                **job["result"],
                "train_seed": job.get("train_seed", job["result"].get("train_seed")),
                "status": job.get("status", job["result"].get("status")),
            }
            jobs.append(merged)
        else:
            jobs.append(job)
else:
    try:
        payload = get_json(f"/experiments/{experiment_id}/jobs")
        jobs = payload.get("jobs") or []
        status = "legacy"
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

c1, c2 = st.columns(2)
c1.metric("Status", status or "—")
c2.metric("Jobs", len(jobs))
if stop_info:
    st.caption(f"stop_info: `{stop_info}`")

if status in {"queued", "running"} and not jobs:
    st.info(
        "Waiting for the agent to lease this experiment and post seed results. "
        "Click Refresh after the agent runs."
    )
    st.stop()

done = [
    job
    for job in jobs
    if "metrics" in job and job.get("status", "completed") == "completed"
]
failed = [job.get("train_seed") for job in jobs if job.get("status") == "failed"]
if kind == "legacy" and not failed:
    failed = [job["train_seed"] for job in jobs if "metrics" not in job]

if failed:
    st.warning(f"These training seeds failed: {failed}")

if not done:
    st.info("No completed jobs with metrics yet.")
    st.stop()

metric_names = sorted(
    {
        name
        for job in done
        for values in job.get("metrics", {}).values()
        for name in values
    }
)
if not metric_names:
    st.info("No metric values found in completed jobs.")
    st.stop()

metric = st.selectbox("Metric", metric_names)

st.subheader("Seed matrix")
matrix = pd.DataFrame.from_dict(
    {
        job["train_seed"]: {
            seed: values.get(metric) for seed, values in job["metrics"].items()
        }
        for job in done
    },
    orient="index",
)
matrix.index.name = "train seed"
st.dataframe(matrix)

summary_values = [
    value for value in matrix.to_numpy().ravel().tolist() if pd.notna(value)
]
if len(summary_values) >= 2:
    summary = summarize(summary_values)
    st.subheader("Stability")
    mean, std, spread, stable = st.columns(4)
    mean.metric("Mean", f"{summary['mean']:.4f}")
    std.metric("Std", f"{summary['std']:.4f}")
    spread.metric("Spread", f"{summary['spread']:.4f}")
    stable.metric("Stable", "yes" if summary["stable"] else "no")
