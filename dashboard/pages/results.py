"""Results page: pick an experiment and look at its seed matrix and stability."""

import pandas as pd
import requests
import streamlit as st

from src.results import ExperimentResult

API_URL = "http://127.0.0.1:8000"

st.title("Results")

try:
    names = requests.get(f"{API_URL}/experiment", timeout=10).json()["experiments"]
except requests.ConnectionError:
    st.error("The API call failed")
    st.stop()

if not names:
    st.info("No results yet. Run an experiment on the Runner page.")
    st.stop()

name = st.selectbox("Experiment", names)
result = ExperimentResult.from_dict(
    requests.get(f"{API_URL}/experiment/{name}", timeout=10).json()
)

progress = result.progress
st.caption(f"{result.status} · {progress['completed']}/{progress['total']} jobs")
if progress["total"]:
    st.progress((progress["completed"] + progress["failed"]) / progress["total"])
if result.failed:
    st.warning(f"Failed jobs: {[j['error'].splitlines()[-1] for j in result.failed]}")
if not result.metrics:
    st.stop()

metric = st.selectbox("Metric", result.metrics)

st.subheader("Seed matrix")
matrix = pd.DataFrame.from_dict(result.matrix(metric), orient="index")
matrix.index.name = "train seed"
st.dataframe(matrix)

st.subheader("Results")
summary = result.stability()[metric]
cells = st.columns(4)
for cell, label, key in zip(
    cells, ("Mean", "Std", "Spread"), ("mean", "std", "spread")
):
    value = summary.get(key)
    cell.metric(label, "n/a" if value is None else f"{value:.4f}")
cells[3].metric("Stable", {True: "yes", False: "no"}.get(summary["stable"], "n/a"))
