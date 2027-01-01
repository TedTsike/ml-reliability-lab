"""Descriptive group-level performance using held-out binary predictions."""
from dataclasses import dataclass
from probability_metrics import probability_pairs, brier_score
from thresholds import threshold_report


@dataclass(frozen=True)
class GroupResult:
    group: str
    support: int
    positives: int
    accuracy: float
    brier: float
    precision: float | None
    recall: float | None


def subgroup_report(labels, probabilities, groups, threshold=.5):
    """Report groups in first-observed order; group labels must be nonempty strings."""
    pairs = probability_pairs(labels, probabilities)
    groups = list(groups)
    if len(groups) != len(pairs):
        raise ValueError("provide one group per observation")
    if any(not isinstance(g, str) or not g.strip() for g in groups):
        raise ValueError("group IDs must be nonempty strings")
    partitions = {}
    for group, pair in zip(groups, pairs):
        partitions.setdefault(group, []).append(pair)
    results = []
    for group, rows in partitions.items():
        ys, ps = zip(*rows)
        metrics = threshold_report(ys, ps, [threshold])[0]
        results.append(GroupResult(group, len(rows), sum(ys), metrics.accuracy,
                                   brier_score(ys, ps), metrics.precision, metrics.recall))
    return results
