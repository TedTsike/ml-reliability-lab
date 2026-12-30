"""Histogram-based distribution shift diagnostics for one numeric feature."""
from bisect import bisect_right
import math


def histogram_fractions(values, edges):
    """Compute fractions in fixed, strictly increasing finite edge bins.

    Includes underflow and overflow; values exactly on an edge go to the right.
    Use identical reference-selected edges for both windows.
    """
    edges, values = list(edges), list(values)
    if not edges or not values:
        raise ValueError("edges and values must be nonempty")
    if any(not math.isfinite(x) for x in edges + values):
        raise ValueError("edges and values must be finite")
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("edges must be strictly increasing")
    counts = [0] * (len(edges) + 1)
    for x in values:
        counts[bisect_right(edges, x)] += 1
    return [count / len(values) for count in counts]


def histogram_total_variation(reference, current, edges):
    """Half L1 distance between binned proportions, in [0, 1].

    A descriptive drift indicator, not a hypothesis test or evidence of model failure.
    """
    edges = list(edges)
    ref = histogram_fractions(reference, edges)
    cur = histogram_fractions(current, edges)
    return min(1.0, 0.5 * math.fsum(abs(a - b) for a, b in zip(ref, cur)))
