"""Random scores for the pre-registered random-score test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.portfolio.fund_check import random_scores, residualise, score_persistence


def _scores(months=120, n=300, rho=0.8, seed=1) -> pd.Series:
    dates = pd.date_range("2021-01-01", periods=months, freq="MS")
    idx = pd.MultiIndex.from_product([dates, [f"S{i}" for i in range(n)]], names=["date", "symbol"])
    s = random_scores(pd.Series(0.0, index=idx), rho, seed)
    return s.drop(s.index[::7])  # some stocks unscored some months


def test_random_scores_keep_the_target_persistence_and_only_where_scored():
    model = _scores()
    out = random_scores(model, 0.6, seed=0)
    assert out.index.equals(model.index)
    assert abs(score_persistence(out) - 0.6) < 0.03
    assert abs(score_persistence(model) - 0.8) < 0.03


def test_random_scores_are_reproducible_and_differ_by_seed():
    model = _scores(months=12, n=50)
    assert random_scores(model, 0.5, 3).equals(random_scores(model, 0.5, 3))
    assert not np.allclose(random_scores(model, 0.5, 3), random_scores(model, 0.5, 4))


def test_residualise_removes_x_per_date_and_keeps_the_rest():
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2021-01-01", periods=3, freq="MS"), [f"S{i}" for i in range(200)]],
        names=["date", "symbol"],
    )
    x, noise = (
        pd.Series(rng.standard_normal(len(idx)), idx),
        pd.Series(rng.standard_normal(len(idx)), idx),
    )
    slope = pd.Series(np.repeat([0.5, 2.0, -1.0], 200), idx)  # a different slope each date
    res = residualise(3.0 + slope * x + noise, x)
    for _, g in res.groupby(level="date"):
        xg = x.loc[g.index]
        assert abs(g.mean()) < 1e-12 and abs(np.corrcoef(g, xg)[0, 1]) < 1e-12
    assert np.corrcoef(res, noise)[0, 1] > 0.99  # what is left is the part x can't explain
    assert (
        residualise(x, pd.Series(1.0, idx))
        .sub(x - x.groupby(level="date").transform("mean"))
        .abs()
        .max()
        < 1e-12
    )
