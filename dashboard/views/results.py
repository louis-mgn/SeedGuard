"""Results page: seed matrix, stability, lead chart, and mean-of-d interval."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import api, graphs, pdf_export
from src.results import ExperimentResult
from src.stats.baseline_run import align_baseline_scores, baseline_option_label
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
    with st.container(horizontal=True, width="content", gap="small"):
        cancel_button_slot = st.container(width="content")
        pdf_button_slot = st.container(width="content")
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
    agent = detail.get("lease_holder") or detail.get("target_agent")
    if agent:
        st.badge(agent, color="gray", icon=":material/dns:")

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


# Seed scores, lead-vs-spread chart and PDF export
st.divider()
st.header("Case study")
with st.expander("Claimed lead over baseline"):
    st.caption(
        "Enter the improvement claimed for each metric. It is drawn next to the "
        "seed spread in the chart below. One number per metric — not a per-seed "
        "baseline. Kept while this browser tab stays open."
    )

    # Typed leads are remembered per experiment for the browser session
    saved_leads = st.session_state.setdefault("saved_leads", {}).get(experiment_id, {})
    lead_rows = st.data_editor(
        pd.DataFrame(
            {"metric": metrics, "lead": [saved_leads.get(m, "") for m in metrics]}
        ),
        key=f"leads-{experiment_id}",
        column_config={
            "metric": "Metric",
            "lead": st.column_config.TextColumn(
                "Lead over baseline",
                help="Claimed lead over a baseline, e.g. 0.05. Leave empty for none: "
                "without any lead the chart shows mean vs spread.",
                validate=r"^(-?(\d+\.?\d*|\.\d+))?$",  # empty or a number
                alignment="right",
            ),
        },
        disabled=["metric"],
        hide_index=True,
        # This weird calculation makes sure the inner table is not scrollable which annoyed me af
        height=35 * (len(metrics) + 1) + 3,
    )
    st.session_state["saved_leads"][experiment_id] = dict(
        zip(lead_rows["metric"], lead_rows["lead"].fillna(""))
    )
lead_numbers = pd.to_numeric(lead_rows["lead"], errors="coerce")
leads = {
    metric_name: lead
    for metric_name, lead in zip(lead_rows["metric"], lead_numbers)
    if pd.notna(lead)
}

seed_ids = _train_seed_ids(result, metrics)
st.subheader("Baseline per train seed")
if len(seed_ids) < 2:
    st.caption(
        "This experiment only has "
        f"{len(seed_ids)} scored train seed"
        f"{'' if len(seed_ids) == 1 else 's'}. "
        "Mean of d needs at least 2 seeds (sample std and the 95% CI). "
        "Select a completed run with several train seeds in the table above "
        "(for example dummy / linear seeds 1, 2, 3)."
    )
else:
    st.caption(
        "Pick another finished experiment to fill the table, or type scores "
        "by hand. Fill a metric's whole row, or leave it empty. "
        "The claimed lead above is only a fallback for R when this row is empty."
    )

# Other completed runs (not this one) can seed the baseline table.
baseline_candidates = [
    row
    for row in experiment_rows
    if row.get("status") == "completed"
    and row.get("experiment_id") != experiment_id
]
picker_labels = ["None (type by hand)"] + [
    baseline_option_label(row) for row in baseline_candidates
]
picker_ids = [None] + [row["experiment_id"] for row in baseline_candidates]
picked_label = st.selectbox(
    "Baseline experiment",
    picker_labels,
    index=0,
    key=f"baseline-run-picker-{experiment_id}",
    help="Copies that run's per-seed scores into the table below. "
    "You can still edit cells afterward.",
)
picked_baseline_id = picker_ids[picker_labels.index(picked_label)]

fill_state_key = f"baseline_fill:{experiment_id}"
baseline_cells: dict[str, dict[str, float]] = {}
baseline_gap_notes: list[str] = []
if picked_baseline_id:
    cached = st.session_state.get(fill_state_key) or {}
    if cached.get("source_id") != picked_baseline_id:
        try:
            baseline_detail = api.get_experiment(picked_baseline_id)
        except RuntimeError as error:
            st.error(str(error))
            st.stop()
        baseline_result = ExperimentResult.from_detail(baseline_detail)
        baseline_cells, baseline_gap_notes = align_baseline_scores(
            result, baseline_result, metrics
        )
        st.session_state[fill_state_key] = {
            "source_id": picked_baseline_id,
            "cells": baseline_cells,
            "notes": baseline_gap_notes,
        }
    else:
        baseline_cells = cached.get("cells") or {}
        baseline_gap_notes = list(cached.get("notes") or [])
    if baseline_gap_notes:
        st.caption("Gaps from the baseline run: " + "; ".join(baseline_gap_notes))
else:
    st.session_state.pop(fill_state_key, None)

baselines: dict[str, dict[str, float]] = {}
if seed_ids:
    saved_baselines = st.session_state.setdefault("saved_baselines", {}).get(
        experiment_id, {}
    )
    # Prefer a fresh fill from the picker; otherwise keep hand-typed complete rows.
    starter = baseline_cells if picked_baseline_id else saved_baselines
    baseline_frame = pd.DataFrame(
        {
            "metric": metrics,
            **{
                seed_id: pd.Series(
                    [
                        starter.get(metric_name, {}).get(seed_id, pd.NA)
                        for metric_name in metrics
                    ],
                    dtype="Float64",
                )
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
    # Include the picker id in the key so a new choice resets the editor.
    editor_key = (
        f"seed-baselines-{experiment_id}-"
        f"{picked_baseline_id or 'manual'}-{'-'.join(seed_ids)}"
    )
    try:
        edited = st.data_editor(
            baseline_frame,
            key=editor_key,
            column_config=column_config,
            disabled=["metric"],
            width="stretch",
            hide_index=True,
        )
        baselines = _baselines_from_editor(edited, result)
        st.session_state["saved_baselines"][experiment_id] = baselines
    except (TypeError, ValueError) as error:
        st.error(f"Invalid baseline score: {error}")
        st.stop()

scores_table = graphs.seed_scores_table(result, metrics, leads)
st.subheader("Seed scores")
st.dataframe(scores_table, hide_index=True, width="stretch")
st.caption("Spread = best seed minus worst seed.")

figure = graphs.lead_vs_spread_chart(result, metrics, leads, baselines)
st.subheader("Lead vs seed spread")
with st.container(border=True):
    st.pyplot(figure)
st.caption(graphs.R_CAPTION_TEXT)

mean_d_figure = graphs.mean_of_d_chart(result, metrics, baselines)
st.subheader("Mean of d with 95% CI")
if mean_d_figure is None and len(seed_ids) < 2:
    st.info(
        "Nothing to draw yet: this run has fewer than 2 train seeds, so there "
        "is no sample standard deviation or confidence interval of d. "
        "In the experiment table above, pick a completed run with at least "
        "2 seeds (dummy seeds 1–3 or distilbert seeds 1–3 work)."
    )
elif mean_d_figure is None:
    st.info(
        "Fill every train-seed cell for a metric in the baseline table above. "
        "Then this chart shows mean(d) with its 95% confidence interval and a "
        "zero line. An interval entirely above zero means the new run is higher "
        "than the baseline (for higher-is-better metrics)."
    )
else:
    with st.container(border=True):
        st.pyplot(mean_d_figure)
    st.caption(graphs.PAIRED_CAPTION_TEXT)
    st.caption(
        "The dashed line is zero. Whiskers are the 95% Student-t interval of "
        "the mean of d."
    )

compared = graphs.comparison_table(result, metrics, leads, baselines)
if not compared.empty:
    st.subheader("Baseline comparison")
    st.dataframe(compared, hide_index=True, width="stretch")

selected = table.iloc[selected_row]
adapter_name = detail.get("adapter") or selected.get("adapter")
backbone_name = detail.get("backbone") or selected.get("backbone")

# The PDF is only built when the button is clicked; use current baselines
# (picker fill or typed) and both charts so Export matches the page.
with pdf_button_slot:
    st.download_button(
        "Export PDF",
        lambda: pdf_export.build_pdf(
            experiment_id,
            status,
            matrix,
            metric,
            summary,
            scores_table,
            figure,
            adapter=adapter_name,
            backbone=backbone_name,
            metrics=metrics,
            seed_ids=seed_ids,
            baselines=baselines,
            baseline_experiment_id=picked_baseline_id,
            comparison_table=compared,
            mean_d_figure=mean_d_figure,
            leads=leads,
        ),
        file_name=f"seedguard-case-study-{experiment_id[:8]}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        on_click="ignore",
    )
