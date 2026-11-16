"""Results page: pick an experiment and look at its seed matrix and stability."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.stats.stability import summarize

# TODO replace for actual data source once we have it
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

st.title("Results")

# Experiment selector
experiments = sorted(p.name for p in RESULTS_DIR.glob("*") if p.is_dir())
if not experiments:
    st.info(
        "No results yet. Run an experiment first: `poetry run python -m src.api.main`"
    )
    st.stop()

experiment = st.selectbox("Experiment", experiments)

# Repopulate matrix based on experiment selector
jobs = [
    json.loads(p.read_text())
    for p in sorted((RESULTS_DIR / experiment).glob("seed*.json"))
]
done = [job for job in jobs if "metrics" in job]

failed = [job["train_seed"] for job in jobs if "metrics" not in job]
if failed:
    st.warning(f"Failed training seeds (see their result files): {failed}")
if not done:
    st.stop()

# Metric selector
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

# Matrix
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

# Results
summary_values = [
    value for value in matrix.to_numpy().ravel().tolist() if pd.notna(value)
]
if len(summary_values) >= 2:
    summary = summarize(summary_values)
    st.subheader("Results")
    mean, std, spread, stable = st.columns(4)
    mean.metric("Mean", f"{summary['mean']:.4f}")
    std.metric("Std", f"{summary['std']:.4f}")
    spread.metric("Spread", f"{summary['spread']:.4f}")
    stable.metric("Stable", "yes" if summary["stable"] else "no")
