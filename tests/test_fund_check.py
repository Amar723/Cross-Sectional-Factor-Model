"""Random scores for the pre-registered random-score test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.portfolio.fund_check import random_scores, score_persistence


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
