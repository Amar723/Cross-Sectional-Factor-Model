"""Backtest engine and cost model unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.portfolio.backtest import (
    _decile_weights,
    _periods_per_year,
    _short_borrow_cost,
    _summarise,
    _top_n_weights,
    _vs_benchmark,
)
from csfm.portfolio.costs import apply_costs, corwin_schultz_spread_bps


def test_decile_weights_dollar_neutral():
    rng = np.random.default_rng(0)
    scores = pd.Series(rng.standard_normal(50), index=[f"S{i:02d}" for i in range(50)])
    w = _decile_weights(scores, long_q=0.9, short_q=0.1, gross=2.0, per_name_max=0.5)
    assert abs(w.sum()) < 1e-9
    assert abs(w.abs().sum() - 2.0) < 1e-9


def test_decile_weights_respects_per_name_cap():
    rng = np.random.default_rng(0)
    scores = pd.Series(rng.standard_normal(20), index=[f"S{i:02d}" for i in range(20)])
    w = _decile_weights(scores, long_q=0.8, short_q=0.2, gross=2.0, per_name_max=0.10)
    assert w.abs().max() <= 0.10 + 1e-9


def test_top_n_is_long_only_equal_weight():
    scores = pd.Series({"A": 3.0, "B": 2.0, "C": 1.0, "D": np.nan})
    w = _top_n_weights(scores, 2)
    assert w.to_dict() == {"A": 0.5, "B": 0.5}
    assert _top_n_weights(scores, 10).sum() == 1.0  # fewer names than n: all of them


def test_monthly_rebalances_are_twelve_a_year():
    dates = pd.date_range("2021-01-01", "2023-01-01", freq="MS")
    assert np.isclose(_periods_per_year(dates), 12.0, rtol=0.01)


def test_benchmark_relative_summary():
    pnl = pd.DataFrame(
        {"net_pnl": [0.02, 0.01, 0.03, -0.01], "bench": [0.01, 0.01, 0.01, 0.01], "cost": 0.001},
        index=pd.date_range("2021-01-01", periods=4, freq="MS"),
    )
    out = _vs_benchmark(pnl, ppy=12.0)
    assert out["hit_rate_vs_bench"] == 0.5
    assert out["excess_cagr"] > 0  # the portfolio compounds ahead of a flat 1%/month
    assert out["tracking_error"] > 0


def test_summarise_handles_empty():
    out = _summarise(pd.DataFrame())
    assert np.isnan(out["sharpe"])


def test_summarise_positive_pnl_yields_positive_sharpe():
    rng = np.random.default_rng(0)
    pnl = pd.DataFrame(
        {"net_pnl": 0.005 + 0.005 * rng.standard_normal(60), "turnover": 0.5},
        index=pd.bdate_range("2024-01-02", periods=60),
    )
    out = _summarise(pnl, freq_days=5)
    assert out["sharpe"] > 0
    assert out["ann_return"] > 0


def test_apply_costs_zero_when_no_change(tmp_settings):
    w = pd.Series([0.1, -0.1], index=["A", "B"])
    cost = apply_costs(tmp_settings, w, w, None)
    assert cost == 0.0


def test_apply_costs_positive_when_trading(tmp_settings):
    prev = pd.Series([0.0, 0.0], index=["A", "B"])
    new = pd.Series([0.1, -0.1], index=["A", "B"])
    cost = apply_costs(tmp_settings, prev, new, None)
    assert cost > 0


def test_apply_costs_volatile_thin_day_stays_sane(tmp_settings):
    """A 4% daily range on a near-zero-volume day must not read as a 200 bps spread or blow up impact."""
    prev = pd.Series([0.0], index=["A"])
    new = pd.Series([0.01], index=["A"])  # trade 1% of NAV = $100k at the assumed $10M NAV
    px = pd.DataFrame(
        {
            "high": [102.0],
            "low": [98.0],
            "close": [100.0],
            "volume": [10.0],
            "half_spread_bps": [5.0],
            "adv": [5e8],
        },
        index=pd.Index(["A"], name="symbol"),
    )
    cost_bps = apply_costs(tmp_settings, prev, new, px) / 0.01 * 1e4
    assert cost_bps < 30  # fixed 5 + 5 bps spread + ~14 bps impact on $500M ADV


def test_corwin_schultz_returns_at_least_floor():
    high = pd.Series([100.5, 101.0])
    low = pd.Series([99.5, 100.0])
    prev_high = pd.Series([100.2, 100.8])
    prev_low = pd.Series([99.8, 99.9])
    out = corwin_schultz_spread_bps(high, low, prev_high, prev_low, floor_bps=2.0)
    assert (out >= 2.0).all()
    assert (out > 0).all()


def test_corwin_schultz_handles_degenerate_input():
    high = pd.Series([100.0, 100.0])
    low = pd.Series([100.0, 100.0])
    prev_high = pd.Series([100.0, 100.0])
    prev_low = pd.Series([100.0, 100.0])
    out = corwin_schultz_spread_bps(high, low, prev_high, prev_low, floor_bps=2.0)
    assert (out >= 2.0).all()


def test_short_borrow_is_a_cost_not_a_credit(tmp_settings):
    w = pd.Series({"L": 0.5, "S1": -0.3, "S2": -0.2})
    fee = _short_borrow_cost(w, tmp_settings, years=1 / 12)
    assert fee > 0
    assert np.isclose(fee, 0.5 * tmp_settings.costs.short_borrow_bps / 1e4 / 12)
    assert _short_borrow_cost(pd.Series({"L": 1.0}), tmp_settings, years=1 / 12) == 0.0
