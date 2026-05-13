"""Unit tests for the 34 price-based factors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.factors.price import PRICE_FACTORS, compute_log_return, compute_price_factors


def _bigger_panel(n_days: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    rows: list[dict] = []
    for sym, drift in (("AAA", 0.0005), ("BBB", -0.0002), ("CCC", 0.0003), ("SPY", 0.0004)):
        prices = 100.0 * np.exp(np.cumsum(drift + 0.012 * rng.standard_normal(n_days)))
        vols = 1_000_000 * (1 + 0.5 * rng.standard_normal(n_days)).clip(min=0.1)
        for i, d in enumerate(dates):
            px = prices[i]
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": px * (1 + 0.0005 * rng.standard_normal()),
                    "high": px * (1 + 0.005 * abs(rng.standard_normal())),
                    "low": px * (1 - 0.005 * abs(rng.standard_normal())),
                    "close": px,
                    "adj_close": px,
                    "volume": vols[i],
                }
            )
    return pd.DataFrame(rows)


def test_log_return_first_value_is_nan():
    df = _bigger_panel(60)
    r = compute_log_return(df.sort_values(["symbol", "date"]).reset_index(drop=True))
    # first row per symbol -> NaN
    nan_count = df.groupby("symbol", group_keys=False).head(1).shape[0]
    assert int(r.isna().sum()) >= nan_count


def test_price_factors_columns_match_registry():
    df = _bigger_panel(300)
    out = compute_price_factors(df)
    assert list(out.columns) == PRICE_FACTORS
    assert len(out.columns) == 34


def test_price_factors_index_is_date_symbol():
    df = _bigger_panel(300)
    out = compute_price_factors(df)
    assert out.index.names == ["date", "symbol"]


def test_price_factors_have_signal_after_warmup():
    """After 252+ days, momentum/vol/beta should be non-trivial."""
    df = _bigger_panel(400)
    out = compute_price_factors(df)
    last = out.xs(out.index.get_level_values(0).max(), level="date")
    for col in ("vol_20d", "vol_60d", "beta_252d", "rsi_14", "macd_hist"):
        assert last[col].notna().any(), f"{col} all NaN at the latest date"


def test_no_inf_in_factors():
    df = _bigger_panel(300)
    out = compute_price_factors(df)
    assert not np.isinf(out.values).any()


def test_beta_for_benchmark_close_to_one():
    """SPY's beta-vs-SPY should be ~1.0 (in fact identically 1)."""
    df = _bigger_panel(400)
    out = compute_price_factors(df)
    spy = out.xs("SPY", level="symbol")["beta_252d"].dropna()
    assert (spy - 1.0).abs().mean() < 0.05


def test_returns_consistent_with_close():
    df = _bigger_panel(50)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["ret"] = compute_log_return(df)
    for _sym, sub in df.groupby("symbol"):
        sub = sub.dropna()
        # log(close_t / close_{t-1}) reconstructs adj_close ratio
        recon = np.exp(sub["ret"]).iloc[1:].to_numpy()
        true_ratio = sub["adj_close"].iloc[1:].to_numpy() / sub["adj_close"].iloc[:-1].to_numpy()
        np.testing.assert_allclose(recon, true_ratio, rtol=1e-10)
