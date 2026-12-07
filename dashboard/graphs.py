"""The seed table and the lead-vs-spread chart for the Results page."""

import numpy as np
from matplotlib.figure import Figure
import pandas as pd
from src.stats.stability import summarize

# Same colours as .streamlit/config.toml, so the chart blends into the page
BACKGROUND = "#0e1117"
TEXT = "#fafafa"
LEAD_COLOR = "#2ec4b6"
SPREAD_COLOR = "#e89c3f"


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
            row["LEAD OVER BASELINE"] = leads.get(metric)
        rows.append(row)
    return pd.DataFrame(rows)


def lead_vs_spread_chart(result, metrics, leads):
    """Paired horizontal bars per metric: the claimed lead (or the mean) next to the seed spread."""
    means = []
    spreads = []
    most_seeds = 0
    for metric in metrics:
        scores = result.scores(metric)
        mean, spread = mean_and_spread(scores)
        means.append(mean or 0.0)
        spreads.append(spread or 0.0)
        most_seeds = max(most_seeds, len(scores))

    if leads:
        first = [leads.get(metric) or 0.0 for metric in metrics]
        first_name = "ECR's lead over UniCRS (paper)"
        title = "Seed noise next to the gain ECR claims"
    else:
        first = means
        first_name = "Mean across seeds"
        title = "Mean score and seed spread"
    spread_name = f"Spread from the seed alone ({most_seeds} seeds)"

    positions = np.arange(len(metrics))
    height = 0.32

    figure = Figure(
        figsize=(9.5, max(3.6, 0.72 * len(metrics) + 1.6)), facecolor=BACKGROUND
    )
    axes = figure.subplots()
    axes.set_facecolor(BACKGROUND)
    bars = axes.barh(
        positions - height / 2, first, height, color=LEAD_COLOR, label=first_name
    )
    axes.bar_label(bars, fmt="%.4g", padding=4, color=TEXT, fontsize=9)
    bars = axes.barh(
        positions + height / 2, spreads, height, color=SPREAD_COLOR, label=spread_name
    )
    axes.bar_label(bars, fmt="%.4g", padding=4, color=TEXT, fontsize=9)

    axes.set_yticks(positions, metrics, color=TEXT)
    axes.invert_yaxis()  # first metric on top
    axes.set_xticks([])
    # Room for the value labels; negative leads keep their bar
    axes.set_xlim(min(0, *first) * 1.22, (max(0, *first, *spreads) or 1.0) * 1.22)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.legend(
        loc="upper left",
        bbox_to_anchor=(0, 1.14),
        ncol=2,
        frameon=False,
        labelcolor=TEXT,
    )
    axes.set_title(title, color=TEXT, loc="left", pad=28)
    figure.tight_layout()
    figure.subplots_adjust(top=0.82)
    return figure
