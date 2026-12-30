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
