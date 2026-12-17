"""Lead-over-baseline ratio and paired differences across train seeds.

Method 1
    R = lead / std(seed scores).
    ``lead`` is the mean of ``d`` when every train seed has its own baseline.
    Otherwise it is the typed lead (one number per metric). ``std`` is the
    sample standard deviation of this run's per-seed scores, the same value
    as ``summarize`` (divides by n − 1).

Method 2
    d_i = new_i − baseline_i
    then the mean of d, the sample standard deviation of d, and a 95%
    Student-t confidence interval of that mean.
    Every scored seed needs its own baseline. A single number is not copied
    onto the other seeds.
"""

from __future__ import annotations

from math import sqrt
from statistics import mean, stdev
from typing import Any

from src.stats.stability import summarize

# 0.975 quantile of Student's t, df = 1..30. Tabulated so the dashboard
# does not depend on SciPy. Above 30 degrees of freedom, the normal quantile.
_T_95 = (
    None,
    12.7062047362,
    4.3026527297,
    3.1824463053,
    2.7764451052,
    2.5705818356,
    2.4469118511,
    2.3646242516,
    2.3060041352,
    2.2621571628,
    2.2281388520,
    2.2009851601,
    2.1788128297,
    2.1603686565,
    2.1447866879,
    2.1314495456,
    2.1199052992,
    2.1098155778,
    2.1009220402,
    2.0930240544,
    2.0859634473,
    2.0796138447,
    2.0738730679,
    2.0686576104,
    2.0638985616,
    2.0595385528,
    2.0555294386,
    2.0518305165,
    2.0484071418,
    2.0452296421,
    2.0422724563,
)
_NORMAL_975 = 1.9599639845

R_CAPTION = (
    "R = lead / std of the seed scores. "
    "Lead is the mean of d when every train seed has its own baseline; "
    "otherwise it is the typed lead. "
    "Std is the sample standard deviation of this run's scores (n − 1)."
)
PAIRED_CAPTION = (
    "d_i = new_i − baseline_i. "
    "Then the mean of d, the sample standard deviation of d (n − 1), "
    "and a 95% confidence interval of that mean."
)


def t_critical(df: int) -> float:
    """Two-sided 95% Student-t critical value for ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("A t interval needs at least 2 paired seeds.")
    if df < len(_T_95):
        return _T_95[df]
    return _NORMAL_975


def seed_score_std(values: list[float]) -> float | None:
    """Sample std of one metric's per-seed scores. None when fewer than 2."""
    cleaned = [value for value in values if value is not None]
    if len(cleaned) < 2:
        return None
    return summarize(cleaned)["std"]


def effect_ratio(lead: float | None, std: float | None) -> float | None:
    """R = lead / std. Undefined when the lead is missing or the std is 0."""
    if lead is None or std is None or std == 0:
        return None
    return lead / std


def complete_baseline(
    scores: dict[str, float],
    provided: dict[str, float] | None,
) -> dict[str, float] | None:
    """Baseline per scored seed, or None if any seed was left out.

    Extra keys that are not a scored seed are ignored. A missing seed is not
    filled from another seed or from a typed lead.
    """
    if not scores or not provided:
        return None
    cleaned: dict[str, float] = {}
    for seed_id in scores:
        if seed_id not in provided or provided[seed_id] is None:
            return None
        cleaned[seed_id] = float(provided[seed_id])
    return cleaned


def paired_summary(
    scores: dict[str, float],
    baselines: dict[str, float] | None,
) -> dict[str, Any] | None:
    """Mean, sample std, and 95% CI of d_i. None unless every seed is paired.

    Needs at least two paired seeds, because the sample std divides by n − 1.
    """
    cleaned = complete_baseline(scores, baselines)
    if cleaned is None or len(cleaned) < 2:
        return None

    ordered = sorted(cleaned, key=lambda seed_id: (len(seed_id), seed_id))
    differences = [float(scores[seed_id]) - cleaned[seed_id] for seed_id in ordered]
    average = mean(differences)
    std = stdev(differences)  # sample standard deviation (divides by n - 1)
    half = t_critical(len(differences) - 1) * std / sqrt(len(differences))
    return {
        "n": len(differences),
        "seeds": ordered,
        "d": differences,
        "mean": average,
        "std": std,
        "confidence": 0.95,
        "ci_low": average - half,
        "ci_high": average + half,
    }


def metric_comparison(
    metric: str,
    label: str,
    scores: dict[str, float],
    typed_lead: float | None,
    baselines: dict[str, float] | None,
) -> dict[str, Any]:
    """R and, when the baseline row is complete, the summary of d."""
    std_scores = seed_score_std(list(scores.values()))
    paired = paired_summary(scores, baselines)
    if paired is not None:
        lead: float | None = paired["mean"]
        source: str | None = "mean_d"
    elif typed_lead is not None:
        lead = float(typed_lead)
        source = "typed_lead"
    else:
        lead = None
        source = None
    return {
        "metric": metric,
        "label": label,
        "lead": lead,
        "lead_source": source,
        "std": std_scores,
        "r": effect_ratio(lead, std_scores),
        "paired": paired,
    }
