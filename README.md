# ML Reliability Lab

A dependency-free Python toolkit for learning how to evaluate ML systems beyond aggregate accuracy. All examples use synthetic data; no training data or external downloads are required. AI-assisted learning project.

## Setup

Python 3.10 or newer. Run all tests with:

```sh
python -m unittest discover -v
```

## Split integrity

```python
from split_checks import validate_chronological_split, validate_group_disjoint
validate_chronological_split([("sample-a", 1)], [("sample-b", 2)])
validate_group_disjoint(["machine-A"], ["machine-B"])
```

Checks strict temporal boundaries, duplicate IDs, row overlap and group leakage. Passing the checks does not establish independent labels, leakage-free features or generalization.

## Probabilistic prediction quality

```python
from probability_metrics import brier_score, binary_log_loss
print(brier_score([0, 1], [0.5, 0.5]))      # 0.25
print(binary_log_loss([0, 1], [0.5, 0.5]))  # approximately 0.693
```

Both are lower-is-better metrics. Log loss uses natural logarithms and an explicit true-class probability floor to handle confident wrong predictions. The Brier score combines calibration and discrimination; neither score proves reliability on new data.

## Reliability diagrams and calibration error

```python
from calibration import reliability_bins, expected_calibration_error
print(expected_calibration_error([0, 1], [0.2, 0.8], n_bins=2))  # about 0.2
print(reliability_bins([0, 1], [0.2, 0.8], n_bins=2))
```

Compare predicted positive-class probabilities with observed positive frequencies. Empty bins have no estimates. ECE depends on binning and sample size; report bin counts and evaluate on held-out predictions, not training data.

## Distribution shift

```python
from drift import histogram_total_variation
print(histogram_total_variation([0, 0, 1, 1], [0, 1, 1, 1], edges=[0.5])) # 0.25
```

Fixed reference-selected edges include both tails. Histogram total variation measures how much the binned feature proportions differ (0 = same distribution, 1 = disjoint bins). It is not a statistical test, and drift alone does not establish accuracy degradation. Use it alongside labeled evaluation.
