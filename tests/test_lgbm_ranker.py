"""LightGBM LambdaRank trainer smoke tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.dataset import TrainingDataset, group_sizes_per_date, split_train_test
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


def _monthly_ds(end: str = "2022-12-01") -> TrainingDataset:
    """Two symbols on the first of each month from 2018: date structure only."""
    dates = pd.date_range("2018-01-01", end, freq="MS")
    idx = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"])
    return TrainingDataset(
        X=pd.DataFrame({"f": np.arange(len(idx), dtype=float)}, index=idx),
        y=pd.Series(0.0, index=idx),
        dates=pd.DatetimeIndex(idx.get_level_values("date")),
        feature_cols=["f"],
    )


class _Stub:
    def predict(self, X, num_iteration=None):
        return np.zeros(len(X))


def test_tuning_window_drops_labels_that_reach_the_test_period():
    train, test = split_train_test(
        _monthly_ds(), "2018-01-01", "2020-12-31", "2021-01-01", "2022-12-31", purge_days=190
    )
    # 2020-06-01 + 190d = 2020-12-08 is the last label to end before 2021
    assert train.dates.max() == pd.Timestamp("2020-06-01")
    assert test.dates.min() == pd.Timestamp("2021-01-01")


def test_refit_purges_fit_labels_that_reach_the_early_stopping_set(monkeypatch):
    from csfm.ml import lgbm_ranker

    ds = _monthly_ds("2020-12-01")
    seen = {}

    def fake_fit_one(params, Xt, yt, dt, Xv, yv, dv):
        seen["fit"], seen["val"] = dt, dv
        return _Stub(), 0.0

    monkeypatch.setattr(lgbm_ranker, "_fit_one", fake_fit_one)
    span = pd.Timedelta(days=190)
    lgbm_ranker._fit_on({}, ds, np.ones(len(ds.dates), dtype=bool), span)
    assert len(seen["fit"]) and len(seen["val"])
    assert seen["fit"].max() + span < seen["val"].min()


def test_walk_forward_only_trains_on_labels_finished_before_each_year(tmp_settings, monkeypatch):
    from csfm.ml import lgbm_ranker

    s = tmp_settings
    s.cv.purge_horizon_days = 190
    s.splits.train_start, s.splits.test_start, s.splits.test_end = (
        "2018-01-01",
        "2021-01-01",
        "2022-12-31",
    )
    ds = _monthly_ds()
    fitted: list[pd.DatetimeIndex] = []

    def fake_fit(params, ds_, mask, span):
        fitted.append(pd.DatetimeIndex(ds_.dates[mask]))
        return _Stub()

    monkeypatch.setattr(lgbm_ranker, "_fit_on", fake_fit)
    _, scores = lgbm_ranker._walk_forward(s, ds, {})
    assert len(fitted) == 2  # one refit per test year
    for year, train_dates in zip((2021, 2022), fitted, strict=True):
        assert train_dates.max() + pd.Timedelta(days=190) < pd.Timestamp(year, 1, 1)
    assert scores.index.get_level_values("date").min() == pd.Timestamp("2021-01-01")
