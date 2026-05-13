"""LightGBM LambdaRank trainer smoke tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.dataset import TrainingDataset, group_sizes_per_date
from csfm.ml.lgbm_ranker import (
    _fit_one,
    _params_from_settings,
    _purged_cv_score,
    bucketize_labels_per_date,
)


def _synthetic_dataset(n_dates: int = 80, n_syms: int = 30, signal: float = 0.7, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    rows = []
    for d in dates:
        eps = rng.standard_normal(n_syms)
        x1 = eps + rng.standard_normal(n_syms) * 0.3
        x2 = rng.standard_normal(n_syms)
        y = signal * eps + (1 - signal) * rng.standard_normal(n_syms)
        for i, sym in enumerate(f"S{j:02d}" for j in range(n_syms)):
            rows.append({"date": d, "symbol": sym, "x1": x1[i], "x2": x2[i], "y": y[i]})
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    X = df[["x1", "x2"]]
    y_ = df["y"]
    return TrainingDataset(
        X=X,
        y=y_,
        dates=pd.DatetimeIndex(X.index.get_level_values("date")),
        feature_cols=["x1", "x2"],
    )


def test_bucketize_returns_integer_grades():
    dates = pd.bdate_range("2024-01-02", periods=4)
    rng = np.random.default_rng(0)
    rows = [
        {"date": d, "symbol": f"S{i:02d}", "y": rng.standard_normal()}
        for d in dates
        for i in range(20)
    ]
    df = pd.DataFrame(rows).set_index(["date", "symbol"])
    buck = bucketize_labels_per_date(df["y"], n_buckets=5)
    assert buck.dtype.kind == "i"
    assert set(buck.unique()).issubset({0, 1, 2, 3, 4})


def test_group_sizes_match_per_date_counts():
    dates = pd.DatetimeIndex(list(pd.bdate_range("2024-01-02", periods=3).repeat(4)))
    g = group_sizes_per_date(dates)
    assert (g == 4).all()
    assert g.sum() == 12


def test_fit_one_lifts_validation_ic_above_zero(tmp_settings):
    ds = _synthetic_dataset(signal=0.9, n_dates=60, n_syms=40)
    n = len(ds.dates)
    cut = int(0.7 * n)
    p = _params_from_settings(tmp_settings)
    p["n_estimators"] = 100
    p["early_stopping_rounds"] = 20
    Xt, yt, dt = ds.X.iloc[:cut], ds.y.iloc[:cut], ds.dates[:cut]
    Xv, yv, dv = ds.X.iloc[cut:], ds.y.iloc[cut:], ds.dates[cut:]
    _, ic = _fit_one(p, Xt, yt, dt, Xv, yv, dv)
    assert ic > 0.05


def test_purged_cv_returns_finite_score(tmp_settings):
    from csfm.ml.cv import PurgedKFold

    ds = _synthetic_dataset(signal=0.8, n_dates=100, n_syms=25)
    p = _params_from_settings(tmp_settings)
    p["n_estimators"] = 60
    p["early_stopping_rounds"] = 10
    cv = PurgedKFold(n_splits=3, purge_horizon_days=5, embargo_pct=0.02)
    score = _purged_cv_score(p, ds, cv)
    assert np.isfinite(score)
