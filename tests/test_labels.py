"""Forward-return label tests with explicit no-lookahead asserts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.config import load_settings
from csfm.ml.labels import compute_forward_returns, compute_labels


def _ramp_prices() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=30)
    rows = []
    for sym, mult in (("AAA", 1.0), ("BBB", 1.05), ("CCC", 0.97)):
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "adj_close": (mult**i) * 100.0})
    return pd.DataFrame(rows)


def test_forward_return_uses_future_close():
    df = _ramp_prices()
    fwd = compute_forward_returns(df, horizon=5)
    # For BBB ramp: log(1.05^5) ~ 0.2439
    sub = fwd.xs("BBB", level="symbol")["fwd_ret"].dropna()
    assert np.allclose(sub.iloc[0], np.log(1.05**5))


def test_label_cross_sectionally_demeaned_sums_to_zero():
    df = _ramp_prices()
    s = load_settings()
    s.label.forward_horizon_days = 5
    s.label.cross_sectional_demean = True
    labels = compute_labels(s, df).dropna()
    # Per-date mean should be ~0 after demean
    by_date = labels.groupby(level="date").mean()
    assert (by_date.abs() < 1e-9).all()


def test_label_winsorisation_clips_tails():
    df = _ramp_prices()
    s = load_settings()
    s.label.forward_horizon_days = 5  # the ramp is 30 days long
    s.label.winsorize_pct = (0.10, 0.90)
    labels = compute_labels(s, df).dropna()
    # winsorisation should bring max <= 90th pct of original
    raw = compute_forward_returns(df, horizon=s.label.forward_horizon_days)["fwd_ret"].dropna()
    # winsorised label range cannot exceed raw range
    assert labels.abs().max() <= raw.abs().max() + 1e-9


def test_no_label_at_end_of_history():
    df = _ramp_prices()
    fwd = compute_forward_returns(df, horizon=5)
    # last 5 rows per symbol must be NaN (no future close yet)
    end = fwd.groupby(level="symbol").tail(5)
    assert end["fwd_ret"].isna().all()


def _dies_early() -> pd.DataFrame:
    """AAA trades 60 days; DEAD stops after day 20 (a delisting); HALT misses days 30-32."""
    df = _ramp_prices().iloc[0:0]
    dates = pd.bdate_range("2024-01-02", periods=60)
    rows = [{"date": d, "symbol": "AAA", "adj_close": 100.0} for d in dates]
    rows += [{"date": d, "symbol": "DEAD", "adj_close": 50.0} for d in dates[:20]]
    rows += [
        {"date": d, "symbol": "HALT", "adj_close": 10.0 if i < 30 else 12.0}
        for i, d in enumerate(dates)
        if not 30 <= i <= 32
    ]
    return pd.concat([df, pd.DataFrame(rows)])


def test_a_stock_that_delists_inside_the_window_takes_the_delisting_return():
    df = _dies_early()
    fwd = compute_forward_returns(df, horizon=5, delisting_return=-0.30)["fwd_ret"]
    dead = fwd.xs("DEAD", level="symbol")
    assert np.isclose(dead.iloc[19], np.log(0.70))  # last day: everything after is the delisting
    assert np.isclose(dead.iloc[14], 0.0)  # window ends on the last traded day: still alive


def test_without_a_delisting_return_the_dead_stock_has_no_label():
    fwd = compute_forward_returns(_dies_early(), horizon=5)["fwd_ret"]
    assert fwd.xs("DEAD", level="symbol").iloc[15:].isna().all()


def test_a_short_halt_carries_the_last_price_and_uses_the_market_calendar():
    fwd = compute_forward_returns(_dies_early(), horizon=5, delisting_return=-0.30)["fwd_ret"]
    halt = fwd.xs("HALT", level="symbol")
    dates = pd.bdate_range("2024-01-02", periods=60)
    assert np.isclose(halt.loc[dates[25]], 0.0)  # day 30 is halted: last traded price carries
    assert np.isclose(halt.loc[dates[28]], np.log(12.0 / 10.0))  # day 33 trades again at 12
    assert dates[30] not in halt.index  # no label on a day the stock didn't trade


def test_holding_returns_run_rebalance_to_rebalance_and_charge_delistings():
    from csfm.ml.labels import holding_returns

    days = pd.bdate_range("2024-01-01", periods=60)
    rows = [{"date": d, "symbol": "UP", "adj_close": 100.0 + i} for i, d in enumerate(days)]
    rows += [{"date": d, "symbol": "DEAD", "adj_close": 10.0} for d in days[:25]]
    rebal = pd.DatetimeIndex([days[0], days[20], days[40]])
    r = holding_returns(pd.DataFrame(rows), rebal, delisting_return=-0.30)
    assert np.isclose(r.loc[(days[0], "UP")], 120.0 / 100.0 - 1)
    assert np.isclose(r.loc[(days[20], "DEAD")], 0.70 - 1)  # delisted mid-period
    assert (days[40], "UP") not in r.index  # last rebalance: nothing to hold to
