"""News-sentiment and insider-transaction factors.

Inputs come from :mod:`csfm.data.alpha_vantage_client.parse_news_sentiment`
and ``parse_insider``, then are aggregated to a daily ``(date, symbol)``
panel and joined onto the price calendar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SENTIMENT_FACTORS = [
    # news (6)
    "news_sent_mean_7d",
    "news_sent_mean_30d",
    "news_sent_vol_30d",
    "news_sent_trend",
    "news_count_z",
    "news_sent_relevance_w",
    # insider (5)
    "insider_net_buy_30d",
    "insider_net_buy_90d",
    "insider_txn_count_30d",
    "insider_concentration",
    "insider_cluster_buy",
]


def _coerce_symbol_str(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize symbol join keys from parquet-loaded categoricals to strings."""
    if "symbol" not in df.columns:
        return df
    out = df.copy()
    out["symbol"] = out["symbol"].astype(str)
    return out


# ---------------------------------------------------------------------------
# news
# ---------------------------------------------------------------------------


def _news_to_daily(news: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw news frame to one row per ``(date, symbol)``."""
    if news.empty:
        return pd.DataFrame(columns=["date", "symbol", "n", "score_mean", "score_w", "score_std"])
    df = _coerce_symbol_str(news)
    df["date"] = (
        pd.to_datetime(df["time_published"], errors="coerce", utc=True)
        .dt.tz_convert(None)
        .dt.normalize()
    )
    df = df.dropna(subset=["date", "ticker_sentiment_score"])
    df["w"] = df["relevance_score"].fillna(0.5)
    g = df.groupby(["date", "symbol"], as_index=False)
    out = g.agg(
        n=("ticker_sentiment_score", "size"),
        score_mean=("ticker_sentiment_score", "mean"),
        score_std=("ticker_sentiment_score", "std"),
        wsum=("w", "sum"),
        wscore=("w", lambda w: float(np.nansum(df.loc[w.index, "ticker_sentiment_score"] * w))),
    )
    out["score_w"] = out["wscore"] / out["wsum"].replace(0, np.nan)
    return out[["date", "symbol", "n", "score_mean", "score_w", "score_std"]]


def compute_news_factors(news: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    prices = _coerce_symbol_str(prices)
    daily = _news_to_daily(news)
    base = (
        prices[["date", "symbol"]]
        .drop_duplicates()
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    panel = base.merge(daily, on=["date", "symbol"], how="left").sort_values(["symbol", "date"])
    sym = panel["symbol"]
    score = panel["score_mean"].fillna(0.0)
    nz = panel["n"].fillna(0.0)
    g = score.groupby(sym, sort=False, group_keys=False)
    panel["news_sent_mean_7d"] = g.transform(lambda x: x.rolling(7, min_periods=1).mean())
    panel["news_sent_mean_30d"] = g.transform(lambda x: x.rolling(30, min_periods=1).mean())
    panel["news_sent_vol_30d"] = g.transform(lambda x: x.rolling(30, min_periods=2).std())
    panel["news_sent_trend"] = panel["news_sent_mean_7d"] - panel["news_sent_mean_30d"]
    n_g = nz.groupby(sym, sort=False, group_keys=False)
    nmean = n_g.transform(lambda x: x.rolling(60, min_periods=10).mean())
    nstd = n_g.transform(lambda x: x.rolling(60, min_periods=10).std())
    panel["news_count_z"] = (nz - nmean) / nstd.replace(0, np.nan)
    panel["news_sent_relevance_w"] = (
        panel["score_w"]
        .fillna(0.0)
        .groupby(sym, sort=False, group_keys=False)
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    out = panel.set_index(["date", "symbol"])[
        [
            "news_sent_mean_7d",
            "news_sent_mean_30d",
            "news_sent_vol_30d",
            "news_sent_trend",
            "news_count_z",
            "news_sent_relevance_w",
        ]
    ].astype(float)
    return out


# ---------------------------------------------------------------------------
# insider
# ---------------------------------------------------------------------------


def compute_insider_factors(insider: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    prices = _coerce_symbol_str(prices)
    cols = [
        "insider_net_buy_30d",
        "insider_net_buy_90d",
        "insider_txn_count_30d",
        "insider_concentration",
        "insider_cluster_buy",
    ]
    base = (
        prices[["date", "symbol"]]
        .drop_duplicates()
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    if insider.empty:
        return base.set_index(["date", "symbol"]).reindex(columns=cols, fill_value=np.nan)

    df = _coerce_symbol_str(insider)
    df["date"] = pd.to_datetime(df["transaction_date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])
    sign = df["acquisition_or_disposal"].map({"A": 1.0, "D": -1.0}).fillna(0.0)
    df["dollars"] = sign * df["shares"].fillna(0.0) * df["share_price"].fillna(0.0)
    daily = df.groupby(["date", "symbol"], as_index=False).agg(
        net_dollars=("dollars", "sum"),
        n_txn=("dollars", "size"),
        n_buyers=("executive", "nunique"),
    )

    panel = base.merge(daily, on=["date", "symbol"], how="left").fillna(
        {"net_dollars": 0.0, "n_txn": 0.0, "n_buyers": 0.0}
    )
    sym = panel["symbol"]
    nd = panel["net_dollars"].groupby(sym, sort=False, group_keys=False)
    panel["insider_net_buy_30d"] = nd.transform(lambda x: x.rolling(30, min_periods=1).sum())
    panel["insider_net_buy_90d"] = nd.transform(lambda x: x.rolling(90, min_periods=1).sum())
    panel["insider_txn_count_30d"] = (
        panel["n_txn"]
        .groupby(sym, sort=False, group_keys=False)
        .transform(lambda x: x.rolling(30, min_periods=1).sum())
    )
    panel["insider_concentration"] = (
        panel["n_buyers"]
        .groupby(sym, sort=False, group_keys=False)
        .transform(lambda x: x.rolling(30, min_periods=1).max())
    )
    panel["insider_cluster_buy"] = (panel["insider_net_buy_30d"] > 0).astype(float) * (
        panel["insider_txn_count_30d"] >= 3
    ).astype(float)

    return panel.set_index(["date", "symbol"])[cols].astype(float)
