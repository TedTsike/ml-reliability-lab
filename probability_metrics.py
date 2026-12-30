"""Binary probabilistic prediction metrics using only the standard library."""
import math


def probability_pairs(labels, probabilities):
    """Materialize and validate a nonempty set of paired binary outcomes."""
    labels, probabilities = list(labels), list(probabilities)
    if not labels or len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have equal nonzero length")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("labels must be binary (0 or 1)")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("probabilities must be finite and in [0, 1]")
    return list(zip(labels, probabilities))


def brier_score(labels, probabilities):
    """Mean squared probability error. Lower is better; range [0, 1]."""
    pairs = probability_pairs(labels, probabilities)
    return math.fsum((p - y) ** 2 for y, p in pairs) / len(pairs)


def binary_log_loss(labels, probabilities, epsilon=1e-15):
    """Natural-log loss with an explicit lower clip for the true-class probability.

    A confident wrong prediction is penalized by -log(epsilon) rather than infinity.
    """
    if not math.isfinite(epsilon) or not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be in (0, 0.5)")
    pairs = probability_pairs(labels, probabilities)
    return -math.fsum(math.log(max(epsilon, p if y == 1 else 1 - p))
                      for y, p in pairs) / len(pairs)
