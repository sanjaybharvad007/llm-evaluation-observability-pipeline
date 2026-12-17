"""Small, dependency-free statistics for eval reporting.

Eval datasets are small, so point estimates alone mislead. Every metric is
reported with a bootstrap confidence interval, and run-to-run differences use
a *paired* bootstrap over the cases both runs saw.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]. Matches PostgreSQL's percentile_cont."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_ci(
    values: Sequence[float], *, resamples: int = 2000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean."""
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean(rng.choices(values, k=n)) for _ in range(resamples))
    alpha = (1 - confidence) / 2
    return percentile(means, alpha * 100), percentile(means, (1 - alpha) * 100)


def paired_delta_ci(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of per-case (candidate - baseline) with a bootstrap CI. Inputs must be aligned by case."""
    if len(candidate) != len(baseline):
        raise ValueError("paired comparison needs equally long, case-aligned sequences")
    deltas = [c - b for c, b in zip(candidate, baseline, strict=True)]
    low, high = bootstrap_ci(deltas, resamples=resamples, confidence=confidence, seed=seed)
    return mean(deltas), low, high
