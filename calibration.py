"""Equal-width binary probability calibration diagnostics."""
from dataclasses import dataclass
import math
from probability_metrics import probability_pairs


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_probability: float | None
    observed_fraction: float | None


def reliability_bins(labels, probabilities, n_bins=10):
    """Partition [0, 1] into equal-width bins (last bin includes 1).
    Return empty bins with None means rather than fabricating zero observations.
    """
    if type(n_bins) is not int or not 1 <= n_bins <= 1000:
        raise ValueError("n_bins must be an integer in [1, 1000]")
    groups = [[] for _ in range(n_bins)]
    for y, p in probability_pairs(labels, probabilities):
        groups[min(int(p * n_bins), n_bins - 1)].append((y, p))
    return [
        CalibrationBin(i / n_bins, (i + 1) / n_bins, len(group),
                       math.fsum(p for _, p in group) / len(group) if group else None,
                       math.fsum(y for y, _ in group) / len(group) if group else None)
        for i, group in enumerate(groups)
    ]


def expected_calibration_error(labels, probabilities, n_bins=10):
    """Sample-weighted absolute probability/frequency difference in nonempty bins."""
    bins = reliability_bins(labels, probabilities, n_bins)
    total = sum(b.count for b in bins)
    return math.fsum(b.count * abs(b.mean_probability - b.observed_fraction)
                     for b in bins if b.count) / total
