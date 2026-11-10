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
