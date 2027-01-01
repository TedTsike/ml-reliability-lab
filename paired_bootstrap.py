"""Paired group bootstrap for differences in additive observation-level scores."""
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class BootstrapResult:
    mean_difference: float
    lower: float
    upper: float
    confidence: float
    groups: int
    resamples: int


def _quantile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(sorted_values) - 1)
    weight = position - lo
    return (1 - weight) * sorted_values[lo] + weight * sorted_values[hi]


def paired_group_bootstrap(first, second, groups, *, confidence=.95,
                           n_resamples=1000, seed=0):
    """Sample group IDs uniformly, keeping all paired rows in each sampled group.

    The statistic is row weighted, so larger sampled groups contribute more.
    Assumes independent, representative groups; percentile intervals can be unstable.
    """
    first, second, groups = list(first), list(second), list(groups)
    if not first or len(first) != len(second) or len(first) != len(groups):
        raise ValueError("first, second and groups must have equal nonzero length")
    if type(n_resamples) is not int or not 2 <= n_resamples <= 100000:
        raise ValueError("n_resamples must be an integer in [2, 100000]")
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be finite and in (0, 1)")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    partitions = {}
    for a, b, group in zip(first, second, groups):
        if not isinstance(group, str) or not group.strip():
            raise ValueError("group IDs must be nonempty strings")
        if not math.isfinite(a) or not math.isfinite(b) or not math.isfinite(a - b):
            raise ValueError("scores and differences must be finite")
        partitions.setdefault(group, []).append(a - b)
    if len(partitions) < 2:
        raise ValueError("at least two independent groups are required")
    blocks = [(math.fsum(rows), len(rows)) for rows in partitions.values()]
    observed = math.fsum(total for total, _ in blocks) / len(first)
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        drawn = rng.choices(blocks, k=len(blocks))
        samples.append(math.fsum(total for total, _ in drawn) / sum(n for _, n in drawn))
    samples.sort()
    tail = (1 - confidence) / 2
    return BootstrapResult(observed, _quantile(samples, tail),
                           _quantile(samples, 1-tail), confidence, len(blocks), n_resamples)
