"""Eval metrics tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.eval.metrics import (
    annualised,
    decile_spread,
    drawdown,
    equity_curve,
    factor_exposure_attribution,
    hit_rate,
    turnover_stats,
)


def _scores_with_signal(n_dates: int = 30, n_syms: int = 50, signal: float = 0.6, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    rows = []
    for d in dates:
        eps = rng.standard_normal(n_syms)
        y = signal * eps + (1 - signal) * rng.standard_normal(n_syms)
        for i in range(n_syms):
            rows.append({"date": d, "symbol": f"S{i:02d}", "score": eps[i], "y": y[i]})
    df = pd.DataFrame(rows).set_index(["date", "symbol"])
    return df["score"], df["y"]


def test_decile_spread_positive_when_score_predicts_returns():
    s, y = _scores_with_signal(signal=0.8)
    d = decile_spread(s, y, n_deciles=10)
    spread = d[d["decile"] == -1]["mean_ret"].mean()
    assert spread > 0


def test_hit_rate_above_half_for_real_signal():
    s, y = _scores_with_signal(signal=0.7)
    hr = hit_rate(s, y)
    assert hr > 0.5


def test_turnover_stats_zero_when_static():
    w = pd.DataFrame(
        {"A": [0.1, 0.1, 0.1], "B": [-0.1, -0.1, -0.1]},
        index=pd.bdate_range("2024-01-02", periods=3),
    )
    out = turnover_stats(w)
    assert out["avg_turnover"] == 0.0


def test_turnover_stats_positive_when_changing():
    w = pd.DataFrame(
        {"A": [0.1, 0.2, 0.0], "B": [-0.1, 0.0, -0.2]},
        index=pd.bdate_range("2024-01-02", periods=3),
    )
    out = turnover_stats(w)
    assert out["avg_turnover"] > 0


def test_factor_exposure_basic():
    syms = ["A", "B", "C"]
    dates = pd.bdate_range("2024-01-02", periods=3)
    weights = pd.DataFrame([[0.5, -0.3, -0.2]] * 3, columns=syms, index=dates)
    # Each (date, symbol) row: factor "mom" only loads on symbol A.
    rows = []
    for d in dates:
        for sym in syms:
            rows.append({"date": d, "symbol": sym, "mom": 1.0 if sym == "A" else 0.0})
    factor_panel = pd.DataFrame(rows).set_index(["date", "symbol"])
    exp = factor_exposure_attribution(weights, factor_panel)
    assert exp.shape == (3, 1)
    assert (exp["mom"] == 0.5).all()


def test_equity_curve_and_drawdown():
    pnl = pd.Series([0.01, -0.02, 0.03, -0.01], index=pd.bdate_range("2024-01-02", periods=4))
    eq = equity_curve(pnl)
    assert (eq > 0).all()
    dd = drawdown(pnl)
    assert (dd <= 0).all()
    assert dd.min() < 0


def test_annualised_returns_finite_for_nontrivial_pnl():
    rng = np.random.default_rng(0)
    pnl = pd.Series(
        0.001 + 0.01 * rng.standard_normal(100),
        index=pd.bdate_range("2024-01-02", periods=100),
    )
    out = annualised(pnl, periods_per_year=50)
    for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown"):
        assert np.isfinite(out[k])
