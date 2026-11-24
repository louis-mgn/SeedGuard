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


def plot_lead_vs_spread(payload: dict[str, Any]):
    """Paired horizontal bars from a ``lead_vs_spread`` stats payload.

    Returns a matplotlib Figure ready for ``st.pyplot``.
    """
    labels = list(payload.get("labels") or [])
    series = list(payload.get("series") or [])
    if not labels or len(series) < 2:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No chart data", ha="center", va="center")
        return fig

    primary = series[0]
    secondary = series[1]
    primary_values = [
        float(value) if value is not None else 0.0
        for value in primary.get("values") or []
    ]
    secondary_values = [
        float(value) if value is not None else 0.0
        for value in secondary.get("values") or []
    ]
    # Keep row order matching the payload (top metric first → invert later).
    y = np.arange(len(labels))
    height = 0.35

    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.55 * len(labels) + 1.2)))
    bars_a = ax.barh(
        y + height / 2,
        primary_values,
        height=height,
        color=primary.get("color") or "#4db6ac",
        label=primary.get("label") or primary.get("key"),
    )
    bars_b = ax.barh(
        y - height / 2,
        secondary_values,
        height=height,
        color=secondary.get("color") or "#ffb74d",
        label=secondary.get("label") or secondary.get("key"),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Score delta")
    ax.set_title(payload.get("title") or "Lead vs seed spread")
    ax.legend(loc="lower right", frameon=False)
    ax.axvline(0, color="#888888", linewidth=0.8)

    def _annotate(bars) -> None:
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width,
                bar.get_y() + bar.get_height() / 2,
                f" {width:.4g}",
                va="center",
                ha="left",
                fontsize=8,
            )

    _annotate(bars_a)
    _annotate(bars_b)
    fig.tight_layout()
    return fig


def show_lead_vs_spread(payload: dict[str, Any]) -> None:
    """Render the lead-vs-spread chart in Streamlit."""
    st.subheader(payload.get("title") or "Lead vs seed spread")
    if not payload.get("labels"):
        st.info("Need at least one metric with scores to draw the chart.")
        return
    figure = plot_lead_vs_spread(payload)
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
