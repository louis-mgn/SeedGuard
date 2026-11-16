"""Case-1 stopping rules: adaptive number of training seeds.

Architecture idea (evaluation stability):
- fix min / max seeds and a stability target up front
- run seeds in batches
- stop early when scores look stable enough, or when max seeds is reached

Uses ``src.stats.stability.summarize`` for the stability check.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.stats.stability import summarize


@dataclass(frozen=True)
class StoppingConfig:
    """Rules for how many training seeds to launch.

    Attributes:
            min_seeds: Run at least this many completed train seeds before stopping.
            max_seeds: Hard cap (defaults to the full seed list length when None).
            batch_size: How many new train seeds to launch per round.
            stability_threshold: Max relative std (std/mean) that still counts as stable.
            metric: Metric name used for the stability check (caller usually passes
                    the first metric from the spec).
    """

    min_seeds: int = 2
    max_seeds: int | None = None
    batch_size: int = 2
    stability_threshold: float = 0.05


def next_batch(
    seed_pool: list[int],
    already_run: list[int],
    config: StoppingConfig,
) -> list[int]:
    """Return the next unused train seeds to launch (up to ``batch_size``).

    Raises:
            ValueError: If ``min_seeds`` / ``batch_size`` are invalid.
    """
    if config.min_seeds < 1:
        raise ValueError("min_seeds must be at least 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    remaining = [seed for seed in seed_pool if seed not in set(already_run)]
    if not remaining:
        return []

    # First round: take enough to reach min_seeds when possible.
    if not already_run:
        n = max(config.min_seeds, config.batch_size)
    else:
        n = config.batch_size

    cap = config.max_seeds if config.max_seeds is not None else len(seed_pool)
    slots_left = max(0, cap - len(already_run))
    n = min(n, slots_left, len(remaining))
    return remaining[:n]


def should_stop_sampling(
    scores: list[float | None],
    seeds_completed: int,
    seeds_available: int,
    config: StoppingConfig,
) -> tuple[bool, dict]:
    """Decide whether to stop launching more training seeds.

    Returns:
            ``(stop, info)`` where ``info`` explains the decision and may include a
            stability summary when enough scores exist.
    """
    cap = config.max_seeds if config.max_seeds is not None else seeds_available
    cap = min(cap, seeds_available)

    info: dict = {
        "seeds_completed": seeds_completed,
        "seed_cap": cap,
        "min_seeds": config.min_seeds,
        "stable": None,
        "reason": None,
    }

    if seeds_completed >= cap:
        info["reason"] = "reached_max_seeds"
        return True, info

    if seeds_completed < config.min_seeds:
        info["reason"] = "below_min_seeds"
        return False, info

    clean = [value for value in scores if value is not None]
    if len(clean) < 2:
        info["reason"] = "need_more_scores"
        return False, info

    summary = summarize(clean, threshold=config.stability_threshold)
    info["stable"] = summary["stable"]
    info["stability"] = summary

    if summary["stable"]:
        info["reason"] = "scores_stable"
        return True, info

    info["reason"] = "scores_unstable"
    return False, info
