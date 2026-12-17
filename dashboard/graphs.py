"""Streamlit / matplotlib helpers that only render API stats payloads.

Inputs must already be shaped by ``src.stats.dashboard`` — these helpers
must not recompute mean, spread, or series alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ChartThemeName = Literal["dark", "light"]


@dataclass(frozen=True)
class ChartTheme:
    """Colors for the case-study paired-bar chart."""

    name: ChartThemeName
    figure: str
    panel: str
    lead: str
    spread: str
    ink: str
    muted: str


# Facecolors match Streamlit / style.css page surfaces (forced dark).
# Keep in sync with style.css --sg-* and .streamlit/config.toml [theme].
DARK = ChartTheme(
    name="dark",
    figure="#0e1117",  # --sg-bg-dark / theme.backgroundColor
    panel="#0e1117",  # same as page so axes don't paint a gray inset
    lead="#2ec4b6",  # --sg-lead-dark
    spread="#e89c3f",  # --sg-spread-dark
    ink="#fafafa",  # --sg-text-dark / theme.textColor
    muted="#a3a8b4",  # --sg-muted-dark
)

# Kept for resolve_theme("light") callers; dashboard forces dark only.
LIGHT = ChartTheme(
    name="light",
    figure="#ffffff",
    panel="#ffffff",
    lead="#0f766e",
    spread="#c2410c",
    ink="#31333f",
    muted="#5c5e6a",
)

THEMES: dict[str, ChartTheme] = {"dark": DARK, "light": LIGHT}

# Back-compat aliases used by older imports / captions.
CHARCOAL = DARK.figure
PANEL = DARK.panel
TEAL = DARK.lead
ORANGE = DARK.spread
INK = DARK.ink
MUTED = DARK.muted


def resolve_theme(theme: ChartThemeName | ChartTheme | str | None = None) -> ChartTheme:
    """Return a chart theme; default dark (case-study board)."""
    if isinstance(theme, ChartTheme):
        return theme
    if theme is None:
        return DARK
    key = str(theme).strip().lower()
    return THEMES.get(key, DARK)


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


def _style_axes(ax, theme: ChartTheme) -> None:
    ax.set_facecolor(theme.panel)
    ax.tick_params(colors=theme.ink, labelsize=10)
    ax.xaxis.label.set_color(theme.muted)
    ax.yaxis.label.set_color(theme.ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)


def _annotate_bars(ax, bars, values: list[float], *, color: str) -> None:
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
    theme: ChartTheme,
) -> None:
    """Case-study style: two flat grouped bars per metric, legend on top."""
    n = len(labels)
    left_values = _series_values(left, n)
    right_values = _series_values(right, n)
    y = np.arange(n)
    height = 0.32

    left_color = left.get("color") or theme.lead
    right_color = right.get("color") or theme.spread
    # After invert_yaxis, smaller offset sits above: lead on top, spread below.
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
    ax.set_yticklabels(labels, fontsize=11, color=theme.ink)
    ax.invert_yaxis()
    _style_axes(ax, theme)
    _annotate_bars(ax, bars_left, left_values, color=theme.ink)
    _annotate_bars(ax, bars_right, right_values, color=theme.ink)

    xmax = max([*left_values, *right_values, 0.0])
    ax.set_xlim(0, xmax * 1.22 if xmax > 0 else 1.0)
    ax.set_xticks([])
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.14),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=theme.ink,
        handlelength=1.0,
        handleheight=0.9,
        borderaxespad=0.0,
        columnspacing=1.4,
    )


def plot_lead_vs_spread(
    payload: dict[str, Any],
    theme: ChartThemeName | ChartTheme | str | None = "dark",
):
    """One combined paired chart: lead (or mean) + seed spread.

    Always a single axes with grouped horizontal bars — never a dual panel.
    ``theme`` is ``\"dark\"`` or ``\"light\"`` (default dark).
    """
    colors = resolve_theme(theme)
    labels = list(payload.get("labels") or [])
    series = list(payload.get("series") or [])
    if not labels or len(series) < 2:
        fig, ax = plt.subplots(figsize=(8, 2), facecolor=colors.figure)
        ax.set_facecolor(colors.panel)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No chart data", ha="center", va="center", color=colors.ink)
        return fig

    primary = dict(series[0])
    spread = dict(
        next((item for item in series if item.get("key") == "spread"), series[1])
    )
    # Prefer theme colors over any stale palette baked into the payload.
    primary["color"] = colors.lead
    spread["color"] = colors.spread

    title = payload.get("title") or "Seed noise next to the gain"
    fig, ax = plt.subplots(
        figsize=(9.5, max(3.6, 0.72 * len(labels) + 1.6)),
        facecolor=colors.figure,
    )
    _paired_horizontal_bars(ax, labels, primary, spread, colors)
    _annotate_ratios(ax, list(payload.get("comparisons") or []), colors)
    ax.set_title(title, fontsize=13, color=colors.ink, pad=28, loc="left")
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
    return fig


def _annotate_ratios(ax, comparisons: list[dict[str, Any]], theme: ChartTheme) -> None:
    """Write the precomputed R beside each metric. Does not recompute it."""
    if not comparisons:
        return
    xmin, xmax = ax.get_xlim()
    span = xmax - xmin
    ax.set_xlim(xmin, xmax + span * 0.22)
    for index, row in enumerate(comparisons):
        ratio = row.get("r")
        text = "R = —" if ratio is None else f"R = {ratio:.3g}"
        ax.text(
            xmax + span * 0.02,
            index,
            text,
            va="center",
            ha="left",
            fontsize=9,
            color=theme.ink,
            clip_on=False,
        )


def comparison_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Display table for R and the paired-difference summary. No new maths."""
    rows = []
    sources = {"mean_d": "mean of d", "typed_lead": "typed lead"}
    for row in payload.get("comparisons") or []:
        paired = row.get("paired") or {}
        low = paired.get("ci_low")
        high = paired.get("ci_high")
        interval = "" if low is None or high is None else f"[{low:.4g}, {high:.4g}]"
        rows.append(
            {
                "METRIC": row.get("metric"),
                "R": row.get("r"),
                "LEAD": row.get("lead"),
                "LEAD FROM": sources.get(row.get("lead_source"), ""),
                "STD OF SEEDS": row.get("std"),
                "MEAN OF d": paired.get("mean"),
                "STD OF d": paired.get("std"),
                "95% CI OF MEAN d": interval,
            }
        )
    return pd.DataFrame(rows)


def show_lead_vs_spread(
    payload: dict[str, Any],
    theme: ChartThemeName | ChartTheme | str | None = "dark",
) -> None:
    """Render the case-study lead-vs-spread chart in Streamlit."""
    colors = resolve_theme(theme)
    st.subheader(payload.get("title") or "Seed noise next to the gain")
    if not payload.get("labels"):
        st.info("Need at least one metric with scores to draw the chart.")
        return
    series = payload.get("series") or []
    primary_key = series[0].get("key") if series else None
    if primary_key != "lead":
        st.info(
            "Paste a claimed lead (JSON) above to put that lead next to the "
            "seed spread. Without one, the bars are the mean and the seed spread. "
            "R uses the mean of d when the baseline table is filled for every seed."
        )
    figure = plot_lead_vs_spread(payload, theme=colors)
    st.pyplot(figure, clear_figure=True)
    st.caption(
        "Teal = claimed lead (ECR over UniCRS / baseline) or mean. "
        "Amber = seed spread (best − worst). "
        "R beside each metric is lead / std of the seed scores."
    )
    r_caption = payload.get("r_caption")
    if r_caption:
        st.caption(r_caption)
    paired_caption = payload.get("paired_caption")
    if paired_caption:
        st.caption(paired_caption)
    compared = comparison_dataframe(payload)
    if not compared.empty:
        st.dataframe(compared, width="stretch")
    plt.close(figure)
