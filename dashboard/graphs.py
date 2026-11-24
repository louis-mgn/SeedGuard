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


def _series_values(series: dict[str, Any], n: int) -> list[float]:
    raw = list(series.get("values") or [])
    values: list[float] = []
    for index in range(n):
        value = raw[index] if index < len(raw) else None
        values.append(float(value) if value is not None else 0.0)
    return values


def _annotate_bars(ax, bars, values: list[float]) -> None:
    xmax = max(values) if values else 0.0
    pad = max(xmax * 0.02, 1e-4)
    for bar, value in zip(bars, values):
        ax.text(
            value + pad,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4g}",
            va="center",
            ha="left",
            fontsize=9,
            color="#222222",
        )


def _paired_horizontal_bars(
    ax,
    labels: list[str],
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    title: str,
    xlabel: str,
) -> None:
    """Case-study style: two comparable bars per metric on one axis."""
    n = len(labels)
    left_values = _series_values(left, n)
    right_values = _series_values(right, n)
    y = np.arange(n)
    height = 0.36

    bars_left = ax.barh(
        y + height / 2,
        left_values,
        height=height,
        color=left.get("color") or "#4db6ac",
        label=left.get("label") or left.get("key"),
    )
    bars_right = ax.barh(
        y - height / 2,
        right_values,
        height=height,
        color=right.get("color") or "#ffb74d",
        label=right.get("label") or right.get("key"),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, pad=10)
    ax.axvline(0, color="#888888", linewidth=0.8)
    _annotate_bars(ax, bars_left, left_values)
    _annotate_bars(ax, bars_right, right_values)

    # Room for end labels + legend below (no overlap with bars).
    xmax = max([*left_values, *right_values, 0.0])
    ax.set_xlim(0, xmax * 1.28 if xmax > 0 else 1.0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=9,
    )


def _scales_differ_wildly(a: list[float], b: list[float], ratio: float = 5.0) -> bool:
    """True when the larger series dwarfs the smaller (mean vs tiny spread)."""
    max_a = max(a) if a else 0.0
    max_b = max(b) if b else 0.0
    larger = max(max_a, max_b)
    smaller = min(max_a, max_b)
    if larger <= 0:
        return False
    if smaller <= 0:
        return True
    return (larger / smaller) >= ratio


def plot_lead_vs_spread(payload: dict[str, Any]):
    """Paired horizontal bars: claimed lead (or mean) vs seed spread.

    Matches the ECR case-study chart when the primary series is ``lead``.
    If the primary is ``mean`` and scales differ wildly from spread, uses a
    dual panel so both quantities stay readable.
    """
    labels = list(payload.get("labels") or [])
    series = list(payload.get("series") or [])
    if not labels or len(series) < 2:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No chart data", ha="center", va="center")
        return fig

    primary = series[0]
    spread = next((item for item in series if item.get("key") == "spread"), series[1])
    title = payload.get("title") or "Seed noise next to the gain"
    primary_values = _series_values(primary, len(labels))
    spread_values = _series_values(spread, len(labels))
    use_dual = primary.get("key") == "mean" and _scales_differ_wildly(
        primary_values, spread_values
    )

    if use_dual:
        fig, (ax_mean, ax_spread) = plt.subplots(
            1,
            2,
            figsize=(11, max(3.0, 0.55 * len(labels) + 1.6)),
            sharey=True,
        )
        y = np.arange(len(labels))
        bars_mean = ax_mean.barh(
            y,
            primary_values,
            height=0.55,
            color=primary.get("color") or "#4db6ac",
            label=primary.get("label") or "Mean",
        )
        bars_spread = ax_spread.barh(
            y,
            spread_values,
            height=0.55,
            color=spread.get("color") or "#ffb74d",
            label=spread.get("label") or "Spread",
        )
        for ax, bars, values, panel_title, xlabel in (
            (
                ax_mean,
                bars_mean,
                primary_values,
                primary.get("label") or "Mean",
                "Mean",
            ),
            (
                ax_spread,
                bars_spread,
                spread_values,
                spread.get("label") or "Spread",
                "Spread",
            ),
        ):
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=10)
            ax.invert_yaxis()
            ax.set_title(panel_title, fontsize=11)
            ax.set_xlabel(xlabel)
            ax.axvline(0, color="#888888", linewidth=0.8)
            _annotate_bars(ax, bars, values)
            xmax = max(values) if values else 0.0
            ax.set_xlim(0, xmax * 1.28 if xmax > 0 else 1.0)
        fig.suptitle(title, fontsize=12, y=1.02)
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(9.5, max(3.2, 0.62 * len(labels) + 1.8)))
    _paired_horizontal_bars(
        ax,
        labels,
        primary,
        spread,
        title=title,
        xlabel="Score delta",
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    return fig


def show_lead_vs_spread(payload: dict[str, Any]) -> None:
    """Render the case-study lead-vs-spread chart in Streamlit."""
    st.subheader(payload.get("title") or "Seed noise next to the gain")
    if not payload.get("labels"):
        st.info("Need at least one metric with scores to draw the chart.")
        return
    series = payload.get("series") or []
    primary_key = series[0].get("key") if series else None
    if primary_key != "lead":
        st.info(
            "Paste baseline leads (JSON) above to get the case-study paired chart "
            "(claimed lead vs seed spread on one scale). Without leads, mean and "
            "spread use separate panels when their scales differ."
        )
    figure = plot_lead_vs_spread(payload)
    st.pyplot(figure, clear_figure=True)
    st.caption(
        "Teal = claimed lead (or mean). Orange = seed spread (best − worst). "
        "When both are deltas of similar size they share one axis, as in the "
        "ECR reseeding case study."
    )
    plt.close(figure)
