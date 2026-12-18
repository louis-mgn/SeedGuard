from statistics import mean, stdev


def summarize(
    values, threshold=0.05
):  # Used 5% threshold for std as a default but can be changed
    """Return mean, spread, standard deviation and a stable/not stable verdict for a list of scores.

    Args:
            values: Scores for one metric, e.g. one per seed or one per user. None values are skipped.
            threshold: Largest std / mean that still counts as stable (0.05 = 5%).

    Returns:
            A dict with "mean", "spread", "std", "relative_std" and "stable".
    """
    # Skip scores that could not be measured
    values = [value for value in values if value is not None]
    # If only 1 number, stop with error
    if len(values) < 2:
        raise ValueError("Need at least 2 values to measure variation.")

    average = mean(values)
    std = stdev(values)  # sample standard deviation (divides by n - 1)
    # Std as a share of the mean; avoid dividing by zero
    if std == 0:
        relative_std = 0.0  # all scores identical (also covers all zeros)
    elif average == 0:
        relative_std = float("inf")
    else:
        relative_std = std / abs(average)

    return {
        "mean": average,
        "spread": max(values) - min(values),  # best score minus worst score
        "std": std,
        "relative_std": relative_std,
        "stable": relative_std <= threshold,
    }


def margin_of_error(values):
    "Margin of error (the ± of the 95% confidence interval of the mean) or None."

    values = [value for value in values if value is not None]
    if len(values) < 2:
        return None

    # multipliers for a 95% interval degrees of freedom (n - 1): fewer seeds, bigger multiplier
    t_values = [
        12.706,  # n = 2
        4.303,  # n = 3
        3.182,  # n = 4
        2.776,  # n = 5
        2.571,  # ...
        2.447,
        2.365,
        2.306,
        2.262,  # n = 10
        2.228,
        2.201,
        2.179,
        2.160,
        2.145,
        2.131,
        2.120,
        2.110,
        2.101,
        2.093,  # n = 20
        2.086,
        2.080,
        2.074,
        2.069,
        2.064,
        2.060,
        2.056,
        2.052,
        2.048,
        2.045,
        2.042,  # n = 31
    ]  # beyond this: 2.0 up to 60 degrees of freedom, then 1.96

    degrees = len(values) - 1
    if degrees <= len(t_values):
        t_value = t_values[degrees - 1]
    else:
        t_value = 2.0 if degrees <= 60 else 1.96
    return t_value * stdev(values) / len(values) ** 0.5
