"""The frozen multi-signal score: selection rule and scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.composite import composite_scores, select_signals


def _panel(seed: int = 0, months: int = 60, names: int = 80):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=months, freq="MS")
    idx = pd.MultiIndex.from_product(
        [dates, [f"S{i}" for i in range(names)]], names=["date", "symbol"]
    )
    n = len(idx)
    X = pd.DataFrame(
        {
            "fcf_yield": rng.standard_normal(n),  # value: drives returns up
            "earnings_yield": rng.standard_normal(n),  # value too, but pure noise
            "vol_60d": rng.standard_normal(n),  # risk: drives returns down
            "mom_12_1": rng.standard_normal(n),  # noise
        },
        index=idx,
    )
    y = 0.3 * X["fcf_yield"] - 0.3 * X["vol_60d"] + rng.standard_normal(n)
    return X, y.rename("label")


def test_real_signals_are_kept_with_their_sign_and_noise_is_dropped():
    X, y = _panel()
    stats = select_signals(X, y, fdr=0.10, max_families=5, nw_lags=12).set_index("factor")
    assert stats.loc["fcf_yield", "selected"] and stats.loc["fcf_yield", "sign"] == 1
    assert stats.loc["vol_60d", "selected"] and stats.loc["vol_60d", "sign"] == -1
    assert not stats.loc["mom_12_1", "selected"]


def test_one_factor_per_family():
    X, y = _panel()
    X["book_to_market"] = X["fcf_yield"] + 0.1  # a second strong value factor
    stats = select_signals(X, y, fdr=0.10, max_families=5, nw_lags=12)
    chosen = stats[stats["selected"]]
    assert chosen["family"].is_unique
    assert (chosen["family"] == "value").sum() == 1


def test_at_most_max_families():
    X, y = _panel()
    stats = select_signals(X, y, fdr=0.10, max_families=1, nw_lags=12)
    assert stats["selected"].sum() == 1


def test_score_is_the_mean_of_signed_z_scores():
    X = pd.DataFrame({"fcf_yield": [1.0, -1.0], "vol_60d": [2.0, 0.0]})
    s = composite_scores(X, {"fcf_yield": 1, "vol_60d": -1})
    assert np.allclose(s, [(1.0 - 2.0) / 2, (-1.0 - 0.0) / 2])
