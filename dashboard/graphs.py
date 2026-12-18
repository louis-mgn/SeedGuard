"""The seed table and the model-vs-baseline chart for the Results page."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.stats.stability import margin_of_error, summarize

# Same colours as .streamlit/config.toml, so the chart blends into the page
BACKGROUND = "#0e1117"
TEXT = "#fafafa"
MEAN_COLOR = "#2ec4b6"
BASELINE_COLOR = "#7c9cff"
SPREAD_COLOR = "#e89c3f"
DASHED = (0, (3, 2.5))
BAND = 0.55  # height of metric's bar


def seed_stats(scores):
    """Mean, spread, std and 95% margin of error of per-seed scores (None where unknown)."""
    values = list(scores.values())
    if len(values) < 2:
        return {"mean": values[0] if values else None, "spread": 0.0 if values else None,
                "std": None, "ci": None}  # fmt: skip
    summary = summarize(values)
    return {"mean": summary["mean"], "spread": summary["spread"], "std": summary["std"],
            "ci": margin_of_error(values)}  # fmt: skip


def seed_scores_table(result, metrics, baselines, infer_seeds=None):
    """One row per metric: each train seed's score, mean, std, CI, spread and the baseline."""
    scores = {metric: result.scores(metric, infer_seeds) for metric in metrics}
    seeds = sorted(
        {seed for found in scores.values() for seed in found}, key=lambda s: (len(s), s)
    )

    rows = []
    for metric in metrics:
        stats = seed_stats(result.independent_scores(metric, infer_seeds))
        row = {"METRIC": metric}
        row.update({f"SEED {seed}": scores[metric].get(seed) for seed in seeds})
        row.update(
            {
                "MEAN": stats["mean"],
                "STD": stats["std"],
                "95% CI (±)": stats["ci"],
                "SPREAD": stats["spread"],
            }
        )
        if baselines:
            baseline = baselines.get(metric)
            diff = (
                None if None in (baseline, stats["mean"]) else stats["mean"] - baseline
            )
            row.update(
                {
                    "BASELINE": baseline,
                    "DIFF": diff,  # DIFF = model mean minus baseline
                    "DIFF / STD": diff / stats["std"]
                    if diff is not None and stats["std"]
                    else None,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def mean_vs_baseline_chart(result, metrics, baselines, infer_seeds=None):
    """Per metric a band for the model's mean with a ±std whisker, and a dashed line at the baseline."""
    scores = [result.independent_scores(metric, infer_seeds) for metric in metrics]
    stats = [seed_stats(found) for found in scores]
    means = np.array([item["mean"] or 0.0 for item in stats])
    stds = np.array([item["std"] or 0.0 for item in stats])
    rows = np.arange(len(metrics))
    marked = [(row, baselines[metric]) for row, metric in zip(rows, metrics)
              if baselines.get(metric) is not None]  # fmt: skip

    figure = Figure(
        figsize=(9.5, max(3.6, 0.9 * len(metrics) + 1.6)), facecolor=BACKGROUND
    )
    axes = figure.subplots()
    axes.set_facecolor(BACKGROUND)
    axes.barh(
        rows,
        means,
        BAND,
        color=MEAN_COLOR,
        label=f"New model mean ({max(map(len, scores), default=0)} distinct seeds)",
    )

    # The ±std whisker at the end of each band
    for color, width in ((BACKGROUND, 3.4), (SPREAD_COLOR, 2.0)):
        axes.hlines(rows, means - stds, means + stds, color=color, linewidth=width)
        axes.vlines(np.r_[means - stds, means + stds], np.tile(rows - BAND / 2, 2),
                    np.tile(rows + BAND / 2, 2), color=color, linewidth=width)  # fmt: skip
    for row, mean, std, item in zip(rows, means, stds, stats):
        if item["mean"] is not None:
            text = f"{mean:.4g}" + (f" ± {std:.2g}" if item["std"] else "")
            axes.text(mean + std, row, f"  {text}", va="center", color=TEXT, fontsize=9)

    # The baseline dashed line
    reach = BAND / 2 + 0.08
    for row, value in marked:
        axes.vlines(
            value,
            row - reach,
            row + reach,
            color=BASELINE_COLOR,
            linewidth=2,
            linestyles=DASHED,
            zorder=5,
        )
        axes.text(
            value,
            row - reach,
            f"{value:.4g}",
            ha="center",
            va="bottom",
            color=BASELINE_COLOR,
            fontsize=9,
        )

    low = min([0.0, *(means - stds), *(value for _, value in marked)])
    high = max([0.0, *(means + stds), *(value for _, value in marked)]) or 1.0
    axes.set_xlim(low * 1.22, high * 1.3)  # room for the labels
    axes.set_yticks(rows, metrics, color=TEXT)
    axes.invert_yaxis()  # first metric on top
    axes.set_xticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)

    legend = [(axes.containers[0], axes.containers[0].get_label()),
              (Line2D([], [], color=SPREAD_COLOR, linewidth=2.2, marker="|", markersize=12), "± 1 seed std")]  # fmt: skip
    if marked:
        legend.append(
            (
                Line2D([], [], color=BASELINE_COLOR, linewidth=2, linestyle=DASHED),
                "Baseline",
            )
        )
    axes.legend(
        *zip(*legend),
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(legend),
        frameon=False,
        labelcolor=TEXT,
    )

    title = "Model mean ± seed std" + (" against the baseline" if baselines else "")
    if infer_seeds:
        title += f" (infer seeds {', '.join(infer_seeds)})"
    axes.set_title(title, color=TEXT, loc="left", pad=34)
    figure.tight_layout()
    return figure
