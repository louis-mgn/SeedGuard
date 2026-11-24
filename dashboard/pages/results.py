"""Results page: seed matrix, stability, and dashboard stats charts.

Data sources
------------
* **Option 2 queue** — ``GET /experiments`` then ``GET /experiments/{uuid}``
  (Azure ``experiments`` / ``experiment_jobs`` tables).
* **Legacy sync** — ``GET /experiment`` id list + ``GET /experiments/{id}/jobs``
  (older ``job_results`` rows).
* **Stats charts** — ``POST /experiments/{uuid}/stats`` (case table + lead vs
  spread). Structures come from ``src.stats.dashboard``; this page only renders.

If status is ``queued`` / ``running`` with no jobs yet, the agent has not
posted results — click Refresh after the agent runs.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard import api
from dashboard import graphs
from dashboard.export import build_case_study_pdf
from src.results import ExperimentResult, job_id

st.title("Results")

try:
    experiment_rows = api.list_experiments()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

if not experiment_rows:
    st.info("No results yet. Queue an experiment on the Runner page.")
    st.stop()

labels = [
    f"{row['experiment_id'][:8]}  ·  {row.get('status', '?')}  ·  {str(row.get('created_at', ''))[:16]}"
    for row in experiment_rows
]
experiment_id = experiment_rows[labels.index(st.selectbox("Experiment", labels))][
    "experiment_id"
]

if st.button("Refresh"):
    st.rerun()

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

st.divider()
st.header("Case study charts")
st.caption(
    "Paste metric → claimed lead over a baseline for the paired dark chart "
    '(e.g. `{"mse": 0.05, "r2": 0.02}`). Leave empty to pair mean vs seed '
    "spread on the same chart."
)
leads_text = st.text_area("Baseline leads (JSON object)", value="")
leads: dict[str, float] | None = None
if leads_text.strip():
    try:
        parsed = json.loads(leads_text)
        if not isinstance(parsed, dict):
            raise ValueError("leads must be a JSON object")
        leads = {str(key): float(value) for key, value in parsed.items()}
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        st.error(f"Invalid leads JSON: {error}")
        st.stop()

try:
    stats = api.experiment_stats(experiment_id, leads=leads)
except RuntimeError as error:
    st.error(str(error))
    st.stop()

# Drop any PDF built for a previous experiment / leads selection.
pdf_key = f"case_pdf:{experiment_id}:{leads_text.strip()}:{metric}"
if st.session_state.get("case_pdf_key") != pdf_key:
    st.session_state.pop("case_pdf", None)
    st.session_state["case_pdf_key"] = pdf_key

graphs.show_case_table(stats["case_table"])
graphs.show_lead_vs_spread(stats["lead_vs_spread"])

st.divider()
st.subheader("Export")
st.caption(
    "Click Export PDF to build the file (seed matrix, case table, and chart). "
    "Nothing is generated until you click."
)
if st.button("Export PDF", type="primary"):
    with st.spinner("Building PDF…"):
        st.session_state["case_pdf"] = {
            "name": f"seedguard-case-study-{experiment_id[:8]}.pdf",
            "bytes": build_case_study_pdf(
                experiment_id=experiment_id,
                status=result.status,
                case_table=stats["case_table"],
                lead_vs_spread=stats["lead_vs_spread"],
                seed_matrix=matrix,
                stability=summary,
                metric=metric,
            ),
        }

pdf = st.session_state.get("case_pdf")
if pdf:
    st.download_button(
        "Download PDF",
        data=pdf["bytes"],
        file_name=pdf["name"],
        mime="application/pdf",
    )
