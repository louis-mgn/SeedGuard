"""The seed table and the lead-vs-spread chart for the Results page."""

import numpy as np
from matplotlib.figure import Figure
import pandas as pd
from src.stats.stability import summarize

# Same colours as .streamlit/config.toml, so the chart blends into the page
BACKGROUND = "#0e1117"
TEXT = "#fafafa"
MEAN_COLOR = "#2ec4b6"
LEAD_COLOR = "#7c9cff"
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


def seed_scores_table(result, metrics, leads, infer_seeds=None):
    """One row per metric: the score of each train seed, mean, spread and the optional lead."""
    scores = {metric: result.scores(metric, infer_seeds) for metric in metrics}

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


def lead_vs_spread_chart(result, metrics, leads, infer_seeds=None):
    """Horizontal bars per metric: mean and seed spread, plus the claimed lead where one is given."""
    means = []
    spreads = []
    most_seeds = 0
    for metric in metrics:
        scores = result.scores(metric, infer_seeds)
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
    if infer_seeds:
        title += f" (infer seeds {', '.join(infer_seeds)})"

    positions = np.arange(len(metrics))
    height = 0.8 / len(bar_sets)

    figure = Figure(
        figsize=(9.5, max(3.6, 0.9 * len(metrics) + 1.6)), facecolor=BACKGROUND
    )
    axes = figure.subplots()
    axes.set_facecolor(BACKGROUND)
    for index, (values, name, color) in enumerate(bar_sets):
        offset = (index - (len(bar_sets) - 1) / 2) * height
        bars = axes.barh(positions + offset, values, height, color=color, label=name)
        labels = [
            "" if values is lead_values and metric not in leads else f"{value:.4g}"
            for metric, value in zip(metrics, values)
        ]
        axes.bar_label(bars, labels=labels, padding=4, color=TEXT, fontsize=9)
    every_value = [value for values, _, _ in bar_sets for value in values]

    axes.set_yticks(positions, metrics, color=TEXT)
    axes.invert_yaxis()  # first metric on top
    axes.set_xticks([])
    # Room for the value labels; negative leads keep their bar
    axes.set_xlim(min(0, *every_value) * 1.22, (max(0, *every_value) or 1.0) * 1.22)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(bar_sets),
        frameon=False,
        labelcolor=TEXT,
    )
    axes.set_title(title, color=TEXT, loc="left", pad=34)
    figure.tight_layout()
    return figure
