"""The seed table and case-study charts for the Results page."""

from __future__ import annotations

from math import floor, log10
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.stats.dashboard import short_metric_label
from src.stats.paired import PAIRED_CAPTION, R_CAPTION, metric_comparison
from src.stats.stability import summarize

# Same colours as .streamlit/config.toml, so the chart blends into the page
BACKGROUND = "#0e1117"
TEXT = "#fafafa"
MEAN_COLOR = "#2ec4b6"
LEAD_COLOR = "#7c9cff"
SPREAD_COLOR = "#e89c3f"
ZERO_COLOR = "#a3a8b4"


def _fmt(value: float | None) -> str:
    """Four significant digits in plain decimal form (no scientific notation)."""
    if value is None:
        return "—"
    number = float(value)
    if number == 0:
        return "0"
    decimals = max(0, 3 - floor(log10(abs(number))))
    text = f"{number:.{decimals}f}".rstrip("0").rstrip(".")
    return text or "0"


def _finish_chart(
    figure: Figure,
    axes,
    *,
    legend_ncols: int = 1,
    left: float = 0.16,
    right: float = 0.78,
    top: float = 0.93,
    bottom: float = 0.14,
) -> Figure:
    """Legend under the axes; margins leave room for ticks, title, and side labels."""
    legend = axes.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.08),
        ncol=legend_ncols,
        frameon=False,
        labelcolor=TEXT,
        fontsize=9,
        borderaxespad=0.0,
    )
    if legend is not None:
        legend.set_in_layout(True)
    figure.tight_layout()
    figure.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    return figure


def mean_and_spread(scores):
    """Mean and best-minus-worst of one metric's per-seed scores (None if there are none)."""
    values = list(scores.values())
    if len(values) >= 2:
        summary = summarize(values)
        return summary["mean"], summary["spread"]
    if len(values) == 1:
        return values[0], 0.0
    return None, None


def seed_scores_table(result, metrics, leads):
    """One row per metric: the score of each train seed, mean, spread and the optional lead."""
    scores = {metric: result.scores(metric) for metric in metrics}

    seed_set = set()  # seeds seen in any metric
    for metric_scores in scores.values():
        seed_set.update(metric_scores)
    seeds = sorted(seed_set, key=lambda seed: (len(seed), seed))

    rows = []
    for metric in metrics:
        mean, spread = mean_and_spread(scores[metric])
        row = {"METRIC": metric}
        for seed in seeds:
            row[f"SEED {seed}"] = scores[metric].get(seed)
        row["MEAN"] = mean
        row["SPREAD"] = spread
        if leads:
            row["LEAD OVER BASELINE"] = str(leads[metric]) if metric in leads else ""
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(result, metrics, leads, baselines):
    """R and the paired-difference summary. No chart maths beyond ``metric_comparison``."""
    sources = {"mean_d": "mean of d", "typed_lead": "typed lead"}
    rows = []
    for metric in metrics:
        typed = leads.get(metric) if leads else None
        baseline = (baselines or {}).get(metric)
        row = metric_comparison(
            metric,
            short_metric_label(metric),
            result.scores(metric),
            typed,
            baseline,
        )
        paired = row.get("paired") or {}
        low = paired.get("ci_low")
        high = paired.get("ci_high")
        interval = (
            ""
            if low is None or high is None
            else f"[{_fmt(low)}, {_fmt(high)}]"
        )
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


def lead_vs_spread_chart(result, metrics, leads, baselines=None):
    """Horizontal bars per metric: mean and seed spread, plus the claimed lead where one is given.

    When every train seed has a baseline, R is annotated beside each metric.
    """
    means = []
    spreads = []
    most_seeds = 0
    for metric in metrics:
        scores = result.scores(metric)
        mean, spread = mean_and_spread(scores)
        means.append(mean or 0.0)
        spreads.append(spread or 0.0)
        most_seeds = max(most_seeds, len(scores))

    # (values, legend name, colour); metrics without a lead get no lead bar and no label
    bar_sets = [(means, "Mean across seeds", MEAN_COLOR)]
    lead_values = None
    if leads:
        lead_values = [leads.get(metric, 0.0) for metric in metrics]
        bar_sets.append((lead_values, "Claimed lead over baseline", LEAD_COLOR))
    bar_sets.append(
        (spreads, f"Spread from the seed alone ({most_seeds} seeds)", SPREAD_COLOR)
    )
    title = (
        "Seed noise next to the claimed gain" if leads else "Mean score and seed spread"
    )

    positions = np.arange(len(metrics))
    height = 0.8 / len(bar_sets)

    figure = Figure(
        figsize=(9.5, max(3.4, 0.72 * len(metrics) + 1.5)), facecolor=BACKGROUND
    )
    axes = figure.subplots()
    axes.set_facecolor(BACKGROUND)
    for index, (values, name, color) in enumerate(bar_sets):
        offset = (index - (len(bar_sets) - 1) / 2) * height
        bars = axes.barh(positions + offset, values, height, color=color, label=name)
        labels = [
            "" if values is lead_values and metric not in leads else _fmt(value)
            for metric, value in zip(metrics, values)
        ]
        axes.bar_label(bars, labels=labels, padding=4, color=TEXT, fontsize=9)
    every_value = [value for values, _, _ in bar_sets for value in values]

    tick_labels = [short_metric_label(metric) for metric in metrics]
    axes.set_yticks(positions, tick_labels, color=TEXT)
    axes.invert_yaxis()  # first metric on top
    axes.set_xticks([])
    xmin = min(0, *every_value)
    xmax = max(0, *every_value) or 1.0
    span = max(xmax - xmin, 1e-6)
    # Leave data-space on the right for bar labels (and R when present).
    right_pad = 0.55 * span if (leads or baselines) else 0.35 * span
    axes.set_xlim(xmin - 0.08 * span, xmax + right_pad)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(title, color=TEXT, loc="left", pad=8)

    # Annotate precomputed R on the right when we have leads or baselines.
    if leads or baselines:
        for index, metric in enumerate(metrics):
            typed = leads.get(metric) if leads else None
            row = metric_comparison(
                metric,
                short_metric_label(metric),
                result.scores(metric),
                typed,
                (baselines or {}).get(metric),
            )
            ratio = row.get("r")
            text = "R = —" if ratio is None else f"R = {_fmt(ratio)}"
            axes.text(
                xmax + 0.28 * span,
                index,
                text,
                va="center",
                ha="left",
                fontsize=9,
                color=TEXT,
                clip_on=False,
            )

    return _finish_chart(
        figure,
        axes,
        legend_ncols=min(len(bar_sets), 3),
        right=0.84 if not (leads or baselines) else 0.80,
    )


def mean_of_d_chart(result, metrics, baselines) -> Figure | None:
    """Mean of d with a 95% CI whisker and a zero line.

    Only metrics with a complete per-seed baseline (n ≥ 2) are drawn. An
    interval entirely above zero means the new run beats the baseline for
    that metric when higher is better.
    """
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        baseline = (baselines or {}).get(metric)
        if not baseline:
            continue
        row = metric_comparison(
            metric,
            short_metric_label(metric),
            result.scores(metric),
            None,
            baseline,
        )
        if row.get("paired") is None:
            continue
        rows.append(row)
    if not rows:
        return None

    labels = [row.get("label") or row["metric"] for row in rows]
    means = [float(row["paired"]["mean"]) for row in rows]
    lows = [float(row["paired"]["ci_low"]) for row in rows]
    highs = [float(row["paired"]["ci_high"]) for row in rows]
    positions = np.arange(len(rows))
    err_low = [mean - low for mean, low in zip(means, lows)]
    err_high = [high - mean for mean, high in zip(means, highs)]

    figure = Figure(
        figsize=(9.5, max(3.4, 0.65 * len(rows) + 1.5)), facecolor=BACKGROUND
    )
    axes = figure.subplots()
    axes.set_facecolor(BACKGROUND)
    axes.axvline(0.0, color=ZERO_COLOR, linewidth=1.2, linestyle="--", zorder=1)
    axes.errorbar(
        means,
        positions,
        xerr=[err_low, err_high],
        fmt="o",
        color=MEAN_COLOR,
        ecolor=MEAN_COLOR,
        elinewidth=2,
        capsize=4,
        markersize=7,
        label="Mean of d ± 95% CI",
        zorder=2,
    )

    data_left = min(0.0, *lows)
    data_right = max(0.0, *highs)
    span = max(data_right - data_left, 1e-6)
    # Plenty of data-space on the right so "mean [low, high]" fits inside the axes.
    axes.set_xlim(data_left - 0.12 * span, data_right + 2.4 * span)

    for index, (mean, low, high) in enumerate(zip(means, lows, highs)):
        axes.text(
            high + 0.06 * span,
            index,
            f"{_fmt(mean)} [{_fmt(low)}, {_fmt(high)}]",
            va="center",
            ha="left",
            fontsize=9,
            color=TEXT,
            clip_on=True,
        )
    axes.set_yticks(positions, labels, color=TEXT)
    axes.invert_yaxis()
    axes.set_xlabel("d = new − baseline", color=TEXT)
    axes.tick_params(colors=TEXT, labelsize=10)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(
        "Mean of d with 95% confidence interval",
        color=TEXT,
        loc="left",
        pad=8,
    )
    # Axes can use most of the width; annotations live inside the widened xlim.
    return _finish_chart(figure, axes, legend_ncols=1, right=0.96, top=0.93, bottom=0.14)


# Captions re-exported so the Results page can show the formulas once.
R_CAPTION_TEXT = R_CAPTION
PAIRED_CAPTION_TEXT = PAIRED_CAPTION
