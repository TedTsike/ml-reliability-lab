"""Binary decision metrics at user-specified probability thresholds."""
from dataclasses import dataclass
import math
from probability_metrics import probability_pairs


def _ratio(n, d):
    return n / d if d else None


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def precision(self):
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self):
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def specificity(self):
        return _ratio(self.tn, self.tn + self.fp)

    @property
    def f1(self):
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def accuracy(self):
        return _ratio(self.tp + self.tn, self.tp + self.fp + self.tn + self.fn)

    @property
    def balanced_accuracy(self):
        if self.recall is None or self.specificity is None:
            return None
        return (self.recall + self.specificity) / 2


def threshold_report(labels, probabilities, thresholds):
    """Preserve threshold order, predicting class 1 for p >= threshold."""
    pairs = probability_pairs(labels, probabilities)
    thresholds = list(thresholds)
    if not thresholds or any(not math.isfinite(t) or not 0 <= t <= 1 for t in thresholds):
        raise ValueError("thresholds must be nonempty, finite and in [0, 1]")
    report = []
    for threshold in thresholds:
        tp = fp = tn = fn = 0
        for y, p in pairs:
            predicted = p >= threshold
            if predicted and y == 1:
                tp += 1
            elif predicted:
                fp += 1
            elif y == 0:
                tn += 1
            else:
                fn += 1
        report.append(ThresholdResult(threshold, tp, fp, tn, fn))
    return report
