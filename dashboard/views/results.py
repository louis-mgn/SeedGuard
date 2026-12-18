import pandas as pd
import streamlit as st

from dashboard import api, graphs, pdf_export, tables
from src.results import ExperimentResult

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
    table[["created_at", "adapter", "backbone", "mode", "status", "experiment_id"]],
    column_config={
        "created_at": "Created",
        "adapter": "Adapter",
        "backbone": "Model",
        "mode": "Mode",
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

metric_col, infer_col = st.columns(2)
metric = metric_col.selectbox("Metric", metrics)  # Metric selector
chosen_infer_seeds = infer_col.multiselect(
    "Infer seeds",
    result.infer_seeds,
    placeholder="All infer seeds",
    key=f"infer-seeds-{experiment_id}",  # a new experiment starts with all infer seeds
    disabled=len(result.infer_seeds) < 2,
    help="Pick one or more to show the matrix, stability, seed scores and chart for "
    "those only. Empty means all of them.",
)
infer_seeds = chosen_infer_seeds or None  # None = every infer seed

index_name = "checkpoint" if detail["spec"].get("mode") == "evaluate" else "train seed"
matrix, infer_columns = tables.seed_matrix(result, metric, infer_seeds, index_name)
styled_matrix, has_colours = tables.styled_matrix(matrix, infer_columns)
st.dataframe(styled_matrix)
if has_colours:
    st.caption(
        "Per checkpoint: green is the highest score across infer seeds, red the lowest. "
        "No colour means every infer seed scored the same."
    )


# Stability metrics
st.subheader("Stability")

summary = result.stability(infer_seeds)[metric]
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

st.caption(
    "Across checkpoints (train seeds)"
    + ("" if infer_seeds is None else f", at infer seed(s) {', '.join(infer_seeds)}")
    + "."
)

# The same model counted twice makes the seeds look more alike than they are
for duplicates in result.duplicate_checkpoints():
    st.warning(
        f"{', '.join(duplicates)} are the same trained model (identical checkpoint hash). "
        "They count as separate seeds above, which understates the spread."
    )

# Within each checkpoint: how much does the infer seed change the score?
st.subheader("Stability across infer seeds")
st.dataframe(
    tables.infer_stability_table(result, metric, infer_seeds, index_name),
    width="stretch",
)
st.caption(
    "Per checkpoint, over its infer seeds. Empty means fewer than 2 infer seeds."
)


# Seed scores, model-vs-baseline chart and PDF export
st.divider()
st.header("Case study")
with st.expander("Baseline score"):
    st.caption(
        "Enter the baseline's score for each metric. It is drawn next to the model's mean in the "
        "chart below, and the difference is compared with the seed noise. "
        "Kept while this browser tab stays open."
    )

    # Typed baselines are remembered per experiment for the browser session
    saved = st.session_state.setdefault("saved_baselines", {}).get(experiment_id, {})
    baseline_rows = st.data_editor(
        pd.DataFrame(
            {"metric": metrics, "baseline": [saved.get(m, "") for m in metrics]}
        ),
        key=f"baselines-{experiment_id}",
        column_config={
            "metric": "Metric",
            "baseline": st.column_config.TextColumn(
                "Baseline score",
                help="The baseline's score on this metric, e.g. 0.82. Leave empty for none: "
                "without any baseline the chart shows only the model.",
                validate=r"^(-?(\d+\.?\d*|\.\d+))?$",  # empty or a number
                alignment="right",
            ),
        },
        disabled=["metric"],
        hide_index=True,
        # This weird calculation makes sure the inner table is not scrollable which annoyed me af
        height=35 * (len(metrics) + 1) + 3,
    )
    st.session_state["saved_baselines"][experiment_id] = dict(
        zip(baseline_rows["metric"], baseline_rows["baseline"].fillna(""))
    )
baseline_numbers = pd.to_numeric(baseline_rows["baseline"], errors="coerce")
baselines = {
    metric: baseline
    for metric, baseline in zip(baseline_rows["metric"], baseline_numbers)
    if pd.notna(baseline)
}

table = graphs.seed_scores_table(result, metrics, baselines, infer_seeds)
st.subheader("Seed scores")
st.dataframe(table, hide_index=True, width="stretch")
st.caption(
    "Std and the 95% CI of the mean (t-distribution) count each distinct checkpoint once. "
    "Spread = best seed minus worst seed. DIFF = model mean minus baseline; "
    "DIFF / STD = that difference in seed standard deviations."
)

figure = graphs.mean_vs_baseline_chart(result, metrics, baselines, infer_seeds)
st.subheader("Model vs baseline")
with st.container(border=True):
    st.pyplot(figure)

# The PDF is only built when the button is clicked
with pdf_button_slot:
    st.download_button(
        "Export PDF",
        lambda: pdf_export.build_pdf(
            experiment_id, status, matrix, metric, summary, table, figure, infer_seeds
        ),
        file_name=f"seedguard-case-study-{experiment_id[:8]}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        on_click="ignore",
    )
