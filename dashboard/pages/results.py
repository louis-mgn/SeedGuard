"""Results page: seed matrix, stability, and dashboard stats charts.

Data sources
------------
* **Option 2 queue** — ``GET /experiments`` then ``GET /experiments/{uuid}``
  (Azure ``experiments`` / ``experiment_jobs`` tables).
* **Legacy sync** — ``GET /experiment`` id list + ``GET /experiments/{id}/jobs``
  (older ``job_results`` rows).
* **Stats charts** — ``POST /experiments/{uuid}/stats`` (case table, lead vs
  spread, R, and paired differences). Structures come from
  ``src.stats.dashboard``; this page only renders them.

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
from src.results import ExperimentResult
from src.stats.paired import complete_baseline


def _cell_number(value):
    """Editor cell → float, or None when the user left it blank."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return float(text)
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return float(value)


def _train_seed_ids(result: ExperimentResult, metrics: list[str]) -> list[str]:
    found: set[str] = set()
    for metric in metrics:
        found.update(result.scores(metric))
    return sorted(found, key=lambda seed_id: (len(seed_id), seed_id))


def _baselines_from_editor(edited: pd.DataFrame, result: ExperimentResult) -> dict:
    """One baseline per train seed. A partial row is dropped, not filled in."""
    ready: dict[str, dict[str, float]] = {}
    for record in edited.to_dict(orient="records"):
        metric = str(record.get("metric"))
        scores = result.scores(metric)
        provided: dict[str, float] = {}
        for seed_id in scores:
            number = _cell_number(record.get(seed_id))
            if number is not None:
                provided[seed_id] = number
        if not provided:
            continue
        complete = complete_baseline(scores, provided)
        if complete is None:
            missing = [seed_id for seed_id in scores if seed_id not in provided]
            st.warning(
                f"{metric}: enter a baseline for every train seed "
                f"({', '.join(missing)} still empty). "
                "A single number is not copied across seeds."
            )
            continue
        ready[metric] = complete
    return ready


# Developer mode is kept in the session, so it stays on across reruns until toggled off
is_developer = st.session_state.get("is_developer", False)

# Toolbar
with st.container(
    horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
):
    st.title("Results", width="content")
    with st.container(horizontal=True, width="content"):
        cancel_button_slot = st.container()
        if st.button(
            "Developer info",
            icon=":material/terminal:",
            type="primary" if is_developer else "secondary",
        ):
            st.session_state["is_developer"] = not is_developer
            st.rerun()
        if st.button("", icon=":material/refresh:", help="Refresh"):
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


# Experiment table: select a row to show results
table = pd.DataFrame(experiment_rows)

created = pd.to_datetime(table["created_at"], utc=True)  # the API sends UTC
table["created_at"] = created.dt.tz_convert(st.context.timezone).dt.strftime(
    "%Y-%m-%d %H:%M"
)  # IDK what this syntax is but apparantely shows the browser's timezone instead of the UTC

chosen_status = st.selectbox(
    "Status",
    sorted(table["status"].unique()),
    index=None,
    placeholder="All statuses",
    width=250,
)
if chosen_status:
    table = table[table["status"] == chosen_status]

selection = st.dataframe(
    table[["created_at", "adapter", "backbone", "status", "experiment_id"]],
    column_config={
        "created_at": "Created",
        "adapter": "Adapter",
        "backbone": "Model",
        "status": "Status",
        "experiment_id": "ID",
    },
    hide_index=True,
    height=300,
    on_select="rerun",
    selection_mode="single-row-required",  # radio button
)

selected_row = selection.selection.rows[0]
experiment_id = table.iloc[selected_row]["experiment_id"]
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

# Cancel button in the toolbar, only while the experiment can still be cancelled.
if status in ("queued", "running"):
    with cancel_button_slot:
        if st.button(
            "Cancel experiment", key="cancel", icon=":material/cancel:", type="primary"
        ):
            try:
                api.cancel_experiment(experiment_id)
            except RuntimeError as error:
                st.toast(str(error))
            else:
                st.rerun()


# Filter out not selected metrics
metrics = [m for m in result.metrics if m in detail["spec"]["metrics"]]

# Nothing to show yet: just a message
if not metrics:
    notices = {
        "queued": (st.info, "Waiting for an agent to pick this experiment up."),
        "running": (st.info, "Experiment is running, check back later."),
        "cancelled": (st.warning, "Cancelled before any seed finished."),
        "failed": (st.error, "Failed before any seed finished."),
    }
    show_notice, text = notices.get(status, (st.info, "No results."))
    show_notice(text)
    st.stop()

# Seed matrix
st.subheader("Seed matrix")

metric = st.selectbox("Metric", metrics)  # Metric selector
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

st.divider()
st.header("Case study charts")
st.caption(
    "Paste metric → claimed lead over a baseline for the paired chart "
    '(e.g. `{"mse": 0.05, "r2": 0.02}`). Leave empty to pair mean vs seed '
    "spread on the same chart. This lead is one number per metric. "
    "It is not a per-seed baseline."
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

seed_ids = _train_seed_ids(result, metrics)
st.subheader("Baseline per train seed")
st.caption(
    "For method 2, type each train seed's own baseline score. "
    "Fill a metric's whole row, or leave it empty. "
    "The JSON lead above is only a fallback for R when this row is empty."
)
baselines: dict[str, dict[str, float]] | None = None
if seed_ids:
    baseline_frame = pd.DataFrame(
        {
            "metric": metrics,
            **{
                seed_id: pd.Series([pd.NA] * len(metrics), dtype="Float64")
                for seed_id in seed_ids
            },
        }
    )
    column_config: dict = {
        "metric": st.column_config.TextColumn("Metric"),
    }
    for seed_id in seed_ids:
        column_config[seed_id] = st.column_config.NumberColumn(
            f"Seed {seed_id}", format="%.6g"
        )
    try:
        edited = st.data_editor(
            baseline_frame,
            key=f"seed-baselines-{experiment_id}-{'-'.join(seed_ids)}",
            column_config=column_config,
            disabled=["metric"],
            width="stretch",
        )
        baselines = _baselines_from_editor(edited, result) or None
    except (TypeError, ValueError) as error:
        st.error(f"Invalid baseline score: {error}")
        st.stop()

try:
    stats = api.experiment_stats(experiment_id, leads=leads, baselines=baselines)
except RuntimeError as error:
    st.error(str(error))
    st.stop()

# Drop any PDF built for a previous experiment / leads / baselines selection.
baseline_key = json.dumps(baselines or {}, sort_keys=True)
pdf_key = f"case_pdf:{experiment_id}:{leads_text.strip()}:{baseline_key}:{metric}"
if st.session_state.get("case_pdf_key") != pdf_key:
    st.session_state.pop("case_pdf", None)
    st.session_state["case_pdf_key"] = pdf_key

graphs.show_case_table(stats["case_table"])
graphs.show_lead_vs_spread(stats["lead_vs_spread"], theme="dark")

st.divider()
st.subheader("Export")
pdf = st.session_state.get("case_pdf")
# Single clear flow: Export until ready, then Download only (Export returns
# when experiment / leads / metric change and invalidate the PDF).
if not pdf:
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
                    theme="dark",
                ),
            }
        st.rerun()
else:
    st.caption(
        "PDF ready. Download below. Change leads or metric to invalidate and "
        "show Export again."
    )
    st.download_button(
        "Download PDF",
        data=pdf["bytes"],
        file_name=pdf["name"],
        mime="application/pdf",
        type="primary",
    )
