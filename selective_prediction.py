"""Confidence-based abstention diagnostics for binary probabilistic predictions."""
from dataclasses import dataclass
import math
from probability_metrics import probability_pairs


@dataclass(frozen=True)
class SelectiveResult:
    min_confidence: float
    retained: int
    total: int
    errors: int

    @property
    def coverage(self):
        return self.retained / self.total

    @property
    def risk(self):
        return self.errors / self.retained if self.retained else None


def risk_coverage(labels, probabilities, confidence_thresholds):
    """Retain max(p, 1-p) >= threshold; ties at p=.5 predict class 1."""
    pairs = probability_pairs(labels, probabilities)
    levels = list(confidence_thresholds)
    if not levels or any(not math.isfinite(x) or not .5 <= x <= 1 for x in levels):
        raise ValueError("confidence thresholds must be nonempty, finite and in [0.5, 1]")
    scored = [(max(p, 1 - p), int((p >= .5) != bool(y))) for y, p in pairs]
    results = []
    for level in levels:
        accepted = [error for confidence, error in scored if confidence >= level]
        results.append(SelectiveResult(level, len(accepted), len(pairs), sum(accepted)))
    return results
