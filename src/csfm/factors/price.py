"""Price-, momentum-, volatility-, and liquidity-based factors.

All functions take a long-format ``prices`` DataFrame
(``date, symbol, open, high, low, close, adj_close, volume``) plus a
benchmark symbol (typically ``SPY``) and return a DataFrame with one
column per factor, indexed by ``(date, symbol)``.

The factor names match :data:`PRICE_FACTORS` -- 34 features in total.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FACTORS = [
    # momentum / reversal (10)
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "mom_12_1",
    "mom_6_1",
    "mom_3_1",
    "rev_1w",
    "rev_1m",
    "max_ret_21d",
    "dist_52w_high",
    # risk (8)
    "vol_20d",
    "vol_60d",
    "vol_252d",
    "ewma_vol",
    "downside_vol_20d",
    "beta_252d",
    "beta_sq",
    "idio_vol_60d",
    # liquidity / microstructure (5)
    "amihud_illiq_20d",
    "roll_spread",
    "log_dollar_vol_20d",
    "zero_ret_days_21d",
    "vol_spike_z",
    # technical (11)
    "vwap_dev_5d",
    "overnight_ret",
    "intraday_ret",
    "gap_size",
    "obv_z",
    "macd_hist",
    "rsi_14",
    "bollinger_pos",
    "adx_14",
    "max_drawdown_60d",
    "pca1_loading",
]


# ---------------------------------------------------------------------------
# tiny rolling helpers (each takes the per-symbol group key as a Series)
# ---------------------------------------------------------------------------


def _grp(s: pd.Series, key: pd.Series):
    return s.groupby(key, sort=False, group_keys=False)


def _roll_sum(s: pd.Series, key: pd.Series, win: int, minp: int | None = None) -> pd.Series:
    minp = minp if minp is not None else max(2, win // 2)
    return _grp(s, key).transform(lambda x: x.rolling(win, min_periods=minp).sum())


def _roll_mean(s: pd.Series, key: pd.Series, win: int, minp: int | None = None) -> pd.Series:
    minp = minp if minp is not None else max(2, win // 2)
    return _grp(s, key).transform(lambda x: x.rolling(win, min_periods=minp).mean())


def _roll_std(s: pd.Series, key: pd.Series, win: int, minp: int | None = None) -> pd.Series:
    minp = minp if minp is not None else max(2, win // 2)
    return _grp(s, key).transform(lambda x: x.rolling(win, min_periods=minp).std())


def _roll_max(s: pd.Series, key: pd.Series, win: int, minp: int | None = None) -> pd.Series:
    minp = minp if minp is not None else max(2, win // 4)
    return _grp(s, key).transform(lambda x: x.rolling(win, min_periods=minp).max())


def _shift(s: pd.Series, key: pd.Series, n: int) -> pd.Series:
    return _grp(s, key).shift(n)


def _ewm_mean(s: pd.Series, key: pd.Series, span: int) -> pd.Series:
    return _grp(s, key).transform(lambda x: x.ewm(span=span, min_periods=span).mean())


def _ewm_alpha_mean(s: pd.Series, key: pd.Series, alpha: float, minp: int) -> pd.Series:
    return _grp(s, key).transform(lambda x: x.ewm(alpha=alpha, min_periods=minp).mean())


def _cumsum(s: pd.Series, key: pd.Series) -> pd.Series:
    return _grp(s, key).cumsum()


def compute_log_return(df: pd.DataFrame) -> pd.Series:
    """Log adjusted-close return per symbol."""
    return _grp(np.log(df["adj_close"]), df["symbol"]).diff()


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def compute_price_factors(prices: pd.DataFrame, benchmark_symbol: str = "SPY") -> pd.DataFrame:
    """Vectorised computation of all 34 price-based factors."""
    df = prices.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    df["ret"] = compute_log_return(df)

    bench = (
        df.loc[df["symbol"] == benchmark_symbol, ["date", "ret"]]
        .rename(columns={"ret": "bench_ret"})
        .drop_duplicates("date")
    )
    df = df.merge(bench, on="date", how="left")

    sym = df["symbol"]

    # ---- momentum / reversal ----
    df["ret_1d"] = df["ret"]
    df["ret_5d"] = _roll_sum(df["ret"], sym, 5, 3)
    df["ret_21d"] = _roll_sum(df["ret"], sym, 21, 10)
    df["mom_12_1"] = _roll_sum(_shift(df["ret"], sym, 21), sym, 252 - 21, 100)
    df["mom_6_1"] = _roll_sum(_shift(df["ret"], sym, 21), sym, 126 - 21, 50)
    df["mom_3_1"] = _roll_sum(_shift(df["ret"], sym, 21), sym, 63 - 21, 20)
    df["rev_1w"] = -df["ret_5d"]
    df["rev_1m"] = -df["ret_21d"]
    df["max_ret_21d"] = _roll_max(df["ret"], sym, 21, 10)
    df["dist_52w_high"] = df["close"] / _roll_max(df["high"], sym, 252, 63) - 1.0

    # ---- risk ----
    df["vol_20d"] = _roll_std(df["ret"], sym, 20, 10)
    df["vol_60d"] = _roll_std(df["ret"], sym, 60, 20)
    df["vol_252d"] = _roll_std(df["ret"], sym, 252, 63)
    df["ewma_vol"] = _grp(df["ret"], sym).transform(
        lambda x: x.ewm(halflife=10, min_periods=10).std()
    )
    df["downside_vol_20d"] = _grp(df["ret"].where(df["ret"] < 0), sym).transform(
        lambda x: x.rolling(20, min_periods=5).std()
    )
    rb = df["ret"] * df["bench_ret"]
    cov = _roll_mean(rb, sym, 252, 63) - _roll_mean(df["ret"], sym, 252, 63) * _roll_mean(
        df["bench_ret"], sym, 252, 63
    )
    var_b = _grp(df["bench_ret"], sym).transform(lambda x: x.rolling(252, min_periods=63).var())
    df["beta_252d"] = cov / var_b.replace(0, np.nan)
    df["beta_sq"] = df["beta_252d"] ** 2
    resid = df["ret"] - df["beta_252d"] * df["bench_ret"]
    df["idio_vol_60d"] = _roll_std(resid, sym, 60, 20)

    # ---- liquidity / microstructure ----
    df["dollar_vol"] = df["close"] * df["volume"]
    df["log_dollar_vol_20d"] = np.log1p(_roll_mean(df["dollar_vol"], sym, 20, 5).clip(lower=0))
    illiq_raw = df["ret"].abs() / df["dollar_vol"].replace(0, np.nan)
    df["amihud_illiq_20d"] = _roll_mean(illiq_raw, sym, 20, 5)
    df["zero_ret_days_21d"] = _roll_sum((df["ret"].abs() < 1e-8).astype(float), sym, 21, 10)
    cov_lag = _grp(df["ret"], sym).transform(
        lambda x: x.rolling(20, min_periods=10).cov(x.shift(1))
    )
    df["roll_spread"] = 2.0 * np.sqrt(np.maximum(-cov_lag, 0.0))
    vmean = _roll_mean(df["volume"], sym, 20, 10)
    vstd = _roll_std(df["volume"], sym, 20, 10)
    df["vol_spike_z"] = (df["volume"] - vmean) / vstd.replace(0, np.nan)

    # ---- technical ----
    pv = df["close"] * df["volume"]
    df["vwap_dev_5d"] = (
        df["close"]
        / (_roll_sum(pv, sym, 5, 2) / _roll_sum(df["volume"], sym, 5, 2).replace(0, np.nan))
        - 1.0
    )
    df["overnight_ret"] = df["open"] / _shift(df["close"], sym, 1) - 1.0
    df["intraday_ret"] = df["close"] / df["open"].replace(0, np.nan) - 1.0
    df["gap_size"] = df["overnight_ret"].abs()

    obv = _cumsum(np.sign(df["ret"].fillna(0.0)) * df["volume"], sym)
    df["obv_z"] = (obv - _roll_mean(obv, sym, 60, 20)) / _roll_std(obv, sym, 60, 20).replace(
        0, np.nan
    )

    ema12 = _ewm_mean(df["close"], sym, 12)
    ema26 = _ewm_mean(df["close"], sym, 26)
    macd = ema12 - ema26
    df["macd_hist"] = (macd - _ewm_mean(macd, sym, 9)) / df["close"]

    delta = _grp(df["close"], sym).diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_g = _ewm_alpha_mean(gain, sym, alpha=1 / 14, minp=14)
    avg_l = _ewm_alpha_mean(loss, sym, alpha=1 / 14, minp=14)
    rs = avg_g / avg_l.replace(0, np.nan)
    df["rsi_14"] = 100.0 - 100.0 / (1.0 + rs)

    sma20 = _roll_mean(df["close"], sym, 20, 10)
    sd20 = _roll_std(df["close"], sym, 20, 10)
    df["bollinger_pos"] = (df["close"] - sma20) / (2 * sd20.replace(0, np.nan))

    df["adx_14"] = _adx(df, win=14)

    # max drawdown last 60d on adj_close
    rolling_high = _roll_max(df["adj_close"], sym, 60, 15)
    df["max_drawdown_60d"] = df["adj_close"] / rolling_high.replace(0, np.nan) - 1.0

    # cross-sectional PCA loading (per-date)
    df["pca1_loading"] = _pca_loading(df, win=60)

    out = df.set_index(["date", "symbol"])[PRICE_FACTORS].astype(float)
    out = out[~out.index.duplicated(keep="last")]
    return out


# ---------------------------------------------------------------------------
# specialised helpers
# ---------------------------------------------------------------------------


def _adx(df: pd.DataFrame, win: int = 14) -> pd.Series:
    sym = df["symbol"]
    high = df["high"]
    low = df["low"]
    prev_close = _shift(df["close"], sym, 1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    up_move = high - _shift(high, sym, 1)
    down_move = _shift(low, sym, 1) - low
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    atr = _ewm_alpha_mean(tr, sym, alpha=1 / win, minp=win)
    plus_di = (
        100.0 * _ewm_alpha_mean(plus_dm, sym, alpha=1 / win, minp=win) / atr.replace(0, np.nan)
    )
    minus_di = (
        100.0 * _ewm_alpha_mean(minus_dm, sym, alpha=1 / win, minp=win) / atr.replace(0, np.nan)
    )
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return _ewm_alpha_mean(dx, sym, alpha=1 / win, minp=win)


def _pca_loading(df: pd.DataFrame, win: int = 60) -> pd.Series:
    """Per-date loading on the 1st PC of the cross-sectional return covariance.

    Computed only every ``win // 4`` days for speed; in-between values are
    forward-filled within symbol.
    """
    panel = df.pivot_table(index="date", columns="symbol", values="ret", aggfunc="first")
    if panel.shape[1] < 5 or panel.shape[0] < win:
        return pd.Series(np.nan, index=df.index, dtype=float)
    panel = panel.fillna(0.0)
    step = max(1, win // 4)
    loadings = pd.DataFrame(np.nan, index=panel.index, columns=panel.columns, dtype=float)
    for end in range(win, len(panel) + 1, step):
        window = panel.iloc[end - win : end].to_numpy()
        cov = np.cov(window, rowvar=False)
        try:
            _, evecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            continue
        v = evecs[:, -1]
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        loadings.iloc[end - 1] = v
    loadings = loadings.ffill()
    long = loadings.stack().rename("pca1_loading").reset_index()  # noqa: PD013
    long.columns = ["date", "symbol", "pca1_loading"]
    return df.merge(long, on=["date", "symbol"], how="left")["pca1_loading"].astype(float)
