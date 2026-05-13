"""Integration test: factor pipeline + labels + PurgedKFold has no temporal leakage.

A 5-day forward return at date T uses close_{T+5}. If a fold's train set
contains any sample with date >= test_low - 5d AND <= test_high + 5d,
information leaks. We construct a panel, run the full split, and assert no
overlap exists in the label-windowed sense.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.cv import PurgedKFold
from csfm.ml.labels import compute_forward_returns


def _panel(n_dates: int = 200, n_syms: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    rows = []
    for sym in (f"S{i:02d}" for i in range(n_syms)):
        prices = 100.0 * np.exp(np.cumsum(0.001 * rng.standard_normal(n_dates)))
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "adj_close": prices[i]})
    return pd.DataFrame(rows)


def test_no_label_window_leakage():
    horizon = 5
    df = _panel(n_dates=300, n_syms=10)
    labels = compute_forward_returns(df, horizon=horizon).reset_index()
    labels["label_end"] = labels["date"] + pd.Timedelta(days=horizon)

    cv = PurgedKFold(n_splits=5, purge_horizon_days=horizon, embargo_pct=0.01)
    folds = cv.split(labels["date"])
    for f in folds:
        if len(f.test_idx) == 0:
            continue
        test_lo = labels.iloc[f.test_idx]["date"].min()
        test_hi = labels.iloc[f.test_idx]["date"].max() + pd.Timedelta(days=horizon)
        train = labels.iloc[f.train_idx]
        # No train sample's label window may overlap [test_lo, test_hi].
        overlap = (train["date"] <= test_hi) & (train["label_end"] >= test_lo)
        assert not overlap.any(), (
            f"Fold {f.fold} leaks: {overlap.sum()} train rows have a label "
            f"window overlapping the test window {test_lo}..{test_hi}"
        )


def test_train_test_disjoint_at_row_level():
    df = _panel(n_dates=200, n_syms=8)
    cv = PurgedKFold(n_splits=4, purge_horizon_days=5)
    folds = cv.split(df["date"])
    for f in folds:
        common = np.intersect1d(f.train_idx, f.test_idx)
        assert common.size == 0


def test_all_train_dates_are_outside_test_plus_purge():
    df = _panel(n_dates=200, n_syms=8)
    purge = 5
    cv = PurgedKFold(n_splits=4, purge_horizon_days=purge, embargo_pct=0.0)
    folds = cv.split(df["date"])
    for f in folds:
        if len(f.test_dates) == 0 or len(f.train_dates) == 0:
            continue
        gap = f.train_dates.to_numpy()[:, None] - f.test_dates.to_numpy()[None, :]
        # Any |gap| <= purge means leakage
        in_purge = (np.abs(gap) <= np.timedelta64(purge, "D")).any()
        assert not in_purge
