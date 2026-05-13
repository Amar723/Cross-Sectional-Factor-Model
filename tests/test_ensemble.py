"""Per-date z-score ensemble tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.ensemble import ensemble_scores, zscore_per_date


def _scores(seed: int = 0, n_dates: int = 5, n_syms: int = 10) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    rows = []
    for d in dates:
        for i in range(n_syms):
            rows.append({"date": d, "symbol": f"S{i:02d}", "score": rng.standard_normal()})
    return pd.DataFrame(rows).set_index(["date", "symbol"])["score"]


def test_zscore_per_date_zero_mean_unit_std():
    s = _scores()
    z = zscore_per_date(s)
    by_date = z.groupby(level="date")
    assert (by_date.mean().abs() < 1e-9).all()
    assert ((by_date.std() - 1.0).abs() < 1e-9).all()


def test_ensemble_two_models_uniform_weight():
    a = _scores(seed=0)
    b = _scores(seed=1)
    out = ensemble_scores({"a": a, "b": b}, weights={"a": 0.5, "b": 0.5})
    assert not out.empty
    assert out.index.equals(a.index)


def test_ensemble_drops_empty_models():
    a = _scores(seed=0)
    out = ensemble_scores({"a": a, "b": pd.Series(dtype=float)})
    assert out.index.equals(a.index)


def test_ensemble_weights_normalised():
    a = _scores(seed=0)
    b = _scores(seed=1)
    out_5050 = ensemble_scores({"a": a, "b": b}, weights={"a": 0.5, "b": 0.5})
    out_2080 = ensemble_scores({"a": a, "b": b}, weights={"a": 2.0, "b": 8.0})
    out_2080_norm = ensemble_scores({"a": a, "b": b}, weights={"a": 0.2, "b": 0.8})
    pd.testing.assert_series_equal(out_2080, out_2080_norm)
    # And not equal to the 50/50 ensemble
    assert not np.allclose(out_5050.to_numpy(), out_2080.to_numpy())


def test_ensemble_returns_empty_when_no_models():
    out = ensemble_scores({})
    assert out.empty
