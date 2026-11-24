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

# ECR case-study palette (dark charcoal board).
CHARCOAL = "#1a2224"
PANEL = "#1e292a"
TEAL = "#3dbeb3"
ORANGE = "#f0a04b"
INK = "#e8eef0"
MUTED = "#9aa7ab"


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


def _style_dark_axes(ax) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=INK, labelsize=10)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)


def _annotate_bars(ax, bars, values: list[float], *, color: str = INK) -> None:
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
            color=color,
        )


def _paired_horizontal_bars(
    ax,
    labels: list[str],
    left: dict[str, Any],
    right: dict[str, Any],
) -> None:
    """Dark case-study style: two flat grouped bars per metric, legend on top."""
    n = len(labels)
    left_values = _series_values(left, n)
    right_values = _series_values(right, n)
    y = np.arange(n)
    height = 0.32

    left_color = left.get("color") or TEAL
    right_color = right.get("color") or ORANGE
    # After invert_yaxis, smaller offset sits above: teal lead on top, orange below.
    bars_left = ax.barh(
        y - height / 2,
        left_values,
        height=height,
        color=left_color,
        edgecolor=left_color,
        linewidth=0,
        label=left.get("label") or left.get("key"),
        zorder=2,
    )
    bars_right = ax.barh(
        y + height / 2,
        right_values,
        height=height,
        color=right_color,
        edgecolor=right_color,
        linewidth=0,
        label=right.get("label") or right.get("key"),
        zorder=2,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11, color=INK)
    ax.invert_yaxis()
    _style_dark_axes(ax)
    _annotate_bars(ax, bars_left, left_values)
    _annotate_bars(ax, bars_right, right_values)

    xmax = max([*left_values, *right_values, 0.0])
    ax.set_xlim(0, xmax * 1.22 if xmax > 0 else 1.0)
    ax.set_xticks([])
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.14),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        handlelength=1.0,
        handleheight=0.9,
        borderaxespad=0.0,
        columnspacing=1.4,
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

    Dark charcoal case-study styling. When the primary series is ``mean`` and
    scales differ wildly from spread, uses a dual panel so both stay readable.
    """
    labels = list(payload.get("labels") or [])
    series = list(payload.get("series") or [])
    if not labels or len(series) < 2:
        fig, ax = plt.subplots(figsize=(8, 2), facecolor=CHARCOAL)
        ax.set_facecolor(PANEL)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No chart data", ha="center", va="center", color=INK)
        return fig

    primary = dict(series[0])
    spread = dict(
        next((item for item in series if item.get("key") == "spread"), series[1])
    )
    primary.setdefault("color", TEAL)
    spread.setdefault("color", ORANGE)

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
            figsize=(11, max(3.2, 0.58 * len(labels) + 1.8)),
            sharey=True,
            facecolor=CHARCOAL,
        )
        y = np.arange(len(labels))
        for ax, values, color, panel_title in (
            (
                ax_mean,
                primary_values,
                primary.get("color") or TEAL,
                primary.get("label") or "Mean",
            ),
            (
                ax_spread,
                spread_values,
                spread.get("color") or ORANGE,
                spread.get("label") or "Spread",
            ),
        ):
            bars = ax.barh(
                y,
                values,
                height=0.5,
                color=color,
                edgecolor=color,
                linewidth=0,
            )
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=11, color=INK)
            ax.invert_yaxis()
            _style_dark_axes(ax)
            ax.set_title(panel_title, fontsize=11, color=INK, pad=8)
            ax.set_xticks([])
            _annotate_bars(ax, bars, values)
            xmax = max(values) if values else 0.0
            ax.set_xlim(0, xmax * 1.22 if xmax > 0 else 1.0)
        fig.suptitle(title, fontsize=13, color=INK, y=1.02)
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(
        figsize=(9.5, max(3.6, 0.72 * len(labels) + 1.6)),
        facecolor=CHARCOAL,
    )
    _paired_horizontal_bars(ax, labels, primary, spread)
    ax.set_title(title, fontsize=13, color=INK, pad=28, loc="left")
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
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
        "Teal = claimed lead (ECR over UniCRS / baseline). Orange = seed spread "
        "(best − worst). Same scale when both are deltas, as in the ECR reseeding "
        "case study."
    )
    plt.close(figure)
