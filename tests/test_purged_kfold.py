"""PurgedKFold splitter tests with explicit leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csfm.ml.cv import PurgedKFold


def _make_dates(n_unique: int = 100, n_per_day: int = 5) -> pd.Series:
    days = pd.bdate_range("2020-01-01", periods=n_unique)
    rows = []
    for d in days:
        rows.extend([d] * n_per_day)
    return pd.Series(rows)


def test_split_count_and_disjoint_test():
    dates = _make_dates(50, 4)
    cv = PurgedKFold(n_splits=5, purge_horizon_days=5, embargo_pct=0.02)
    folds = cv.split(dates)
    assert len(folds) == 5
    test_unions = set()
    for f in folds:
        # test indices disjoint across folds
        assert not test_unions & set(f.test_idx.tolist())
        test_unions |= set(f.test_idx.tolist())


def test_train_purged_around_test_window():
    dates = _make_dates(60, 3)
    cv = PurgedKFold(n_splits=5, purge_horizon_days=5, embargo_pct=0.02)
    folds = cv.split(dates)
    purge_td = pd.Timedelta(days=5)
    for f in folds:
        if len(f.test_dates) == 0 or len(f.train_dates) == 0:
            continue
        test_lo = f.test_dates.min()
        test_hi = f.test_dates.max()
        # No train sample within [test_lo - 5d, test_hi + 5d + embargo]
        too_close = (
            (f.train_dates >= test_lo - purge_td) & (f.train_dates <= test_hi + purge_td)
        ).any()
        assert not too_close, (
            f"fold {f.fold} leaks: {f.train_dates[(f.train_dates >= test_lo - purge_td)]}"
        )


def test_minimum_dates_required():
    dates = pd.Series(pd.bdate_range("2020-01-01", periods=3))
    cv = PurgedKFold(n_splits=5)
    with pytest.raises(ValueError):
        cv.split(dates)


def test_invalid_n_splits():
    with pytest.raises(ValueError):
        PurgedKFold(n_splits=1)


def test_embargo_at_least_one_day():
    """embargo_pct=0 should still skip exactly the purge horizon."""
    dates = _make_dates(100, 2)
    cv = PurgedKFold(n_splits=5, purge_horizon_days=3, embargo_pct=0.0)
    folds = cv.split(dates)
    purge_td = pd.Timedelta(days=3)
    for f in folds:
        if len(f.test_dates) == 0 or len(f.train_dates) == 0:
            continue
        test_lo = f.test_dates.min()
        test_hi = f.test_dates.max()
        any_inside = (
            (f.train_dates >= test_lo - purge_td) & (f.train_dates <= test_hi + purge_td)
        ).any()
        assert not any_inside


def test_split_indices_partition_dataset():
    """Train + test should sum to <= n_total (some rows are fully purged)."""
    dates = _make_dates(60, 4)
    cv = PurgedKFold(n_splits=4, purge_horizon_days=5)
    folds = cv.split(dates)
    n = len(dates)
    for f in folds:
        assert np.intersect1d(f.train_idx, f.test_idx).size == 0
        assert len(f.train_idx) + len(f.test_idx) <= n
