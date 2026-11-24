"""Streamlit / matplotlib helpers that only render API stats payloads.

Inputs must already be shaped by ``src.stats.dashboard`` — these helpers
must not recompute mean, spread, or series alignment.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D


def case_table_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Build a display DataFrame from a ``case_table`` stats payload."""
    columns = payload.get("columns") or []
    rows = payload.get("rows") or []
    keys = [column["key"] for column in columns]
    labels = {column["key"]: column["label"] for column in columns}
    frame = pd.DataFrame([{key: row.get(key) for key in keys} for row in rows])
    if not frame.empty:
        frame = frame.rename(columns=labels)
    return frame


def show_case_table(payload: dict[str, Any]) -> None:
    """Render the case-study seed table."""
    st.subheader(payload.get("title") or "Seed scores")
    frame = case_table_dataframe(payload)
    if frame.empty:
        st.info("No completed jobs with metrics yet.")
        return
    st.dataframe(frame, width="stretch")
    caption = payload.get("caption")
    if caption:
        st.caption(caption)


def _series_values(series: dict[str, Any], n: int) -> list[float]:
    raw = list(series.get("values") or [])
    values: list[float] = []
    for index in range(n):
        value = raw[index] if index < len(raw) else None
        values.append(float(value) if value is not None else 0.0)
    return values


def plot_lead_vs_spread(payload: dict[str, Any]):
    """Primary score as horizontal bars; seed spread as symmetric error bars.

    Uses the existing ``series`` payload (primary + spread) without reshaping
    values — only the render style changes so spread is not a second bar on
    the same scale.
    """
    labels = list(payload.get("labels") or [])
    series = list(payload.get("series") or [])
    if not labels or not series:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No chart data", ha="center", va="center")
        return fig

    primary = series[0]
    spread_series = next((item for item in series if item.get("key") == "spread"), None)
    if spread_series is None and len(series) > 1:
        spread_series = series[1]

    primary_values = _series_values(primary, len(labels))
    spread_values = (
        _series_values(spread_series, len(labels))
        if spread_series is not None
        else [0.0] * len(labels)
    )
    # Symmetric whiskers: full width equals the reported seed spread.
    half_spread = [value / 2.0 for value in spread_values]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9, max(2.8, 0.55 * len(labels) + 1.4)))
    color = primary.get("color") or "#4db6ac"
    spread_color = (
        (spread_series or {}).get("color") if spread_series is not None else None
    ) or "#ffb74d"

    bars = ax.barh(
        y,
        primary_values,
        height=0.55,
        color=color,
        label=primary.get("label") or primary.get("key"),
        xerr=[half_spread, half_spread],
        error_kw={
            "ecolor": spread_color,
            "elinewidth": 1.6,
            "capsize": 4,
            "capthick": 1.4,
        },
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Score")
    ax.set_title(payload.get("title") or "Mean with seed spread")
    ax.axvline(0, color="#888888", linewidth=0.8)

    for bar, value, spread in zip(bars, primary_values, spread_values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"  {value:.4g}  (±{spread / 2:.4g})",
            va="center",
            ha="left",
            fontsize=8,
        )

    legend_handles = [
        bars,
        Line2D(
            [0],
            [0],
            color=spread_color,
            linewidth=1.6,
            marker="|",
            markersize=10,
            label=(spread_series or {}).get("label")
            or "Spread from the seed alone (± half-range)",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=1,
        frameon=False,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    return fig


def show_lead_vs_spread(payload: dict[str, Any]) -> None:
    """Render the mean/lead chart with seed-spread error bars in Streamlit."""
    st.subheader(payload.get("title") or "Lead vs seed spread")
    if not payload.get("labels"):
        st.info("Need at least one metric with scores to draw the chart.")
        return
    figure = plot_lead_vs_spread(payload)
    st.pyplot(figure, clear_figure=True)
    st.caption(
        "Bars are mean (or claimed lead). Whiskers show seed spread as "
        "± half of (best − worst) so the full whisker width equals the spread."
    )
    plt.close(figure)
