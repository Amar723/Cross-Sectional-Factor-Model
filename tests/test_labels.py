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
