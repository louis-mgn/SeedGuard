"""Results page: pick an experiment and look at its seed matrix and stability."""

import pandas as pd
import requests
import streamlit as st

from src.stats.stability import summarize

API_URL = "http://127.0.0.1:8000"

st.title("Results")

# Experiment selector
try:
    response = requests.get(f"{API_URL}/experiment", timeout=10)
except requests.ConnectionError:
    st.error("The API is not running.")
    st.stop()
if not response.ok:
    st.error(
        response.json().get("detail", response.text)
        if "json" in response.headers.get("content-type", "")
        else response.text
    )
    st.stop()

experiments = response.json()["experiments"]
if not experiments:
    st.info("No results yet. Run an experiment first on the Runner page.")
    st.stop()

experiment = st.selectbox("Experiment", experiments)

# Populate matrix based on the experiment selector
response = requests.get(f"{API_URL}/experiments/{experiment}/jobs", timeout=10)

if not response.ok:
    st.error(
        response.json().get("detail", response.text)
        if "json" in response.headers.get("content-type", "")
        else response.text
    )
    st.stop()

jobs = response.json()["jobs"]
done = [job for job in jobs if "metrics" in job]
failed = [job["train_seed"] for job in jobs if "metrics" not in job]

if failed:
    st.warning(f"These training seeds failed: {failed}")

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
