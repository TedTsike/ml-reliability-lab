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

## Decision thresholds

```python
from thresholds import threshold_report
print(threshold_report([0, 0, 1, 1], [.1, .7, .6, .9], [.5, .8]))
```

The report includes confusion counts, precision, recall, specificity, F1, accuracy and balanced accuracy at each supplied threshold. Scores equal to a threshold predict the positive class. Undefined rates are returned as None, not zero. Select thresholds using validation data and report final performance on an untouched test set; the sweep does not automatically choose a threshold.

## Subgroup evaluation

```python
from subgroup_metrics import subgroup_report
print(subgroup_report([0, 1, 0, 1], [.1, .9, .9, .1], ["A", "A", "B", "B"]))
```

Returns support, positive count, accuracy, Brier score, precision and recall per supplied group. Small or single-class groups can be noisy or have undefined rates. Report support and avoid interpreting descriptive differences as causal evidence or as a complete fairness assessment.

## Selective prediction

```python
from selective_prediction import risk_coverage
print(risk_coverage([0, 1, 0], [.1, .8, .6], [.5, .8, 1]))
```

For a binary classifier, confidence is max(p, 1-p). The report gives coverage and error rate among retained predictions at each minimum confidence. A zero-retention policy has undefined risk, not zero risk. Calibrate or select the policy on validation data and evaluate independently; this does not guarantee safety under distribution shift.

## Paired uncertainty estimates

```python
from paired_bootstrap import paired_group_bootstrap
print(paired_group_bootstrap([0.1, 0.2, 0.4, 0.5],
                             [0.3, 0.4, 0.5, 0.7],
                             ["A", "A", "B", "B"], seed=7))
```

Resamples entire independent groups with replacement and preserves pairing between two models on the same observations. Reports the row-weighted mean difference (first minus second) and a percentile interval. The metric must be a per-observation additive loss or score. With few or dependent groups the interval is unreliable; it is not a formal significance test. Do not use a row bootstrap for dependent observations.
