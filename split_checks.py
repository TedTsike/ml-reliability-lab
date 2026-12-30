"""Basic leakage checks for precomputed train/test splits."""
import math


def validate_chronological_split(train, test):
    """Check (sample_id, numeric_timestamp) pairs.

    Require nonempty splits, unique hashable IDs and strictly separated times.
    Tied times within a split are allowed; ties across the boundary are not.
    This checks split metadata, not feature engineering or label leakage.
    """
    train, test = list(train), list(test)
    if not train or not test:
        raise ValueError("both splits must be nonempty")

    def inspect(rows):
        ids = set()
        times = []
        for sample_id, timestamp in rows:
            if sample_id is None or sample_id == "":
                raise ValueError("sample IDs must be present")
            if sample_id in ids:
                raise ValueError("duplicate sample ID within a split")
            if not math.isfinite(timestamp):
                raise ValueError("timestamps must be finite")
            ids.add(sample_id)
            times.append(timestamp)
        return ids, times

    train_ids, train_times = inspect(train)
    test_ids, test_times = inspect(test)
    if train_ids & test_ids:
        raise ValueError("sample IDs overlap across splits")
    if max(train_times) >= min(test_times):
        raise ValueError("training must end strictly before testing starts")


def validate_group_disjoint(train_groups, test_groups):
    """Reject shared group IDs (e.g., the same patient, machine or vessel)."""
    train, test = list(train_groups), list(test_groups)
    if not train or not test:
        raise ValueError("both group lists must be nonempty")
    if any(g is None or g == "" for g in train + test):
        raise ValueError("group IDs must be present")
    if set(train) & set(test):
        raise ValueError("groups overlap across splits")
