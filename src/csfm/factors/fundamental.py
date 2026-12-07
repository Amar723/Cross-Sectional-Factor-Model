"""Fundamental factors -- value, quality, growth, profitability.

Computed from quarterly statements (income, balance, cashflow, earnings) in
the AV-shaped tables written by :mod:`csfm.data.edgar` (or the older Alpha
Vantage client). When the tables carry a ``filed`` date (EDGAR), a quarter is
available the day after its 10-Q/10-K was filed and market cap uses the
point-in-time share count. Otherwise it falls back to
``fiscalDateEnding + fundamental_publication_lag_days`` and OVERVIEW's
current market cap.

The output is a long-form DataFrame indexed by ``(date, symbol)``,
forward-filled within each symbol so the daily price calendar can join
on it directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings

FUNDAMENTAL_FACTORS = [
    # Value (8)
    "book_to_market",
    "earnings_yield",
    "sales_yield",
    "fcf_yield",
    "ebit_to_ev",
    "ev_to_sales",
    "dividend_yield",
    "payout_ratio",
    # Quality (8)
    "roe",
    "roa",
    "roic",
    "gross_margin",
    "asset_turnover",
    "accruals",
    "leverage",
    "interest_coverage",
    # Growth (5)
    "sales_growth_3y",
    "eps_growth_yoy",
    "margin_trend_4q",
    "asset_growth_neg",
    "capex_to_sales",
    # Profitability (4)
    "gross_profit_to_assets",
    "fcf_to_sales",
    "earnings_stability",
    "f_score_proxy",
]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def _coerce_symbol_str(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize symbol join keys from parquet-loaded categoricals to strings."""
    if "symbol" not in df.columns:
        return df
    out = df.copy()
    out["symbol"] = out["symbol"].astype(str)
    return out


def _coerce_datetime_ns(s: pd.Series) -> pd.Series:
    """Normalize parquet-loaded timestamp precisions before joining."""
    return pd.to_datetime(s, errors="coerce").astype("datetime64[ns]")


def _quarterly_long(stmt_df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Pivot the AV statement frame to ``(symbol, fiscalDateEnding) -> {col: value}``."""
    if stmt_df.empty:
        return pd.DataFrame()
    q = _coerce_symbol_str(stmt_df)
    q = q[q["frequency"] == "quarterly"].copy()
    if q.empty:
        return pd.DataFrame()
    q["fiscalDateEnding"] = pd.to_datetime(q["fiscalDateEnding"], errors="coerce")
    q = q.dropna(subset=["fiscalDateEnding"])
    q = q.sort_values(["symbol", "fiscalDateEnding"])
    q = q.drop_duplicates(["symbol", "fiscalDateEnding"], keep="last")
    q = q.set_index(["symbol", "fiscalDateEnding"])
    return q


def _ttm(group: pd.DataFrame, col: str) -> pd.Series:
    """Trailing twelve months sum (4 quarters) per symbol."""
    if col not in group.columns:
        return pd.Series(np.nan, index=group.index)
    return (
        group[col]
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )


def _ttm_avg(group: pd.DataFrame, col: str) -> pd.Series:
    if col not in group.columns:
        return pd.Series(np.nan, index=group.index)
    return (
        group[col]
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).mean())
    )


def compute_fundamental_factors(
    s: Settings,
    overview: pd.DataFrame,
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cashflow: pd.DataFrame,
    earnings: pd.DataFrame,
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """Build the 25 fundamental factors at quarterly granularity, then expand to daily.

    The expansion uses a forward-asof on (symbol, date) so a quarterly value
    becomes available exactly ``publication_lag_days`` after period end and
    persists until the next quarter publishes.
    """
    prices = _coerce_symbol_str(prices)
    overview = _coerce_symbol_str(overview)
    income = _coerce_symbol_str(income)
    balance = _coerce_symbol_str(balance)
    cashflow = _coerce_symbol_str(cashflow)
    earnings = _coerce_symbol_str(earnings)

    if income.empty or balance.empty:
        return _empty(prices)

    inc = _quarterly_long(income, "income")
    bal = _quarterly_long(balance, "balance")
    cf = _quarterly_long(cashflow, "cashflow")
    earn = _quarterly_long(earnings, "earnings")

    # Align to (symbol, fiscalDateEnding).
    # An empty statement has a RangeIndex and would wipe the (symbol, date) index names.
    parts = {
        k: v for k, v in {"inc": inc, "bal": bal, "cf": cf, "earn": earn}.items() if not v.empty
    }
    if not parts:
        return _empty(prices)
    panel = pd.concat(parts, axis=1)
    if panel.empty:
        return _empty(prices)

    # Helper accessors that return Series indexed by (symbol, fiscalDateEnding).
    def col(stmt: str, name: str) -> pd.Series:
        if (stmt, name) in panel.columns:
            return pd.to_numeric(panel[(stmt, name)], errors="coerce")
        return pd.Series(np.nan, index=panel.index)

    # ---- TTM building blocks ----
    revenue_ttm = (
        col("inc", "totalRevenue")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    gp_ttm = (
        col("inc", "grossProfit")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    ebit_ttm = (
        col("inc", "ebit")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    ni_ttm = (
        col("inc", "netIncome")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    int_exp_ttm = (
        col("inc", "interestExpense")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    cfo_ttm = (
        col("cf", "operatingCashflow")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    capex_ttm = (
        col("cf", "capitalExpenditures")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    div_ttm = (
        col("cf", "dividendPayout")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(4, min_periods=2).sum())
    )
    fcf_ttm = cfo_ttm - capex_ttm.abs()

    # Balance-sheet items (point-in-time).
    total_assets = col("bal", "totalAssets")
    total_assets_avg = total_assets.groupby(level="symbol", group_keys=False).apply(
        lambda x: x.rolling(4, min_periods=2).mean()
    )
    total_equity = col("bal", "totalShareholderEquity")
    total_equity_avg = total_equity.groupby(level="symbol", group_keys=False).apply(
        lambda x: x.rolling(4, min_periods=2).mean()
    )
    total_liab = col("bal", "totalLiabilities")
    short_debt = col("bal", "shortLongTermDebtTotal")
    long_debt = col("bal", "longTermDebt")
    cash = col("bal", "cashAndCashEquivalentsAtCarryingValue")
    accruals_q = col("inc", "netIncome") - col("cf", "operatingCashflow")

    # ---- factors at quarterly granularity ----
    f = pd.DataFrame(index=panel.index)
    # value: requires market-cap which we'll join from OVERVIEW (latest snapshot)
    if not overview.empty:
        ov = overview.drop_duplicates("symbol", keep="last").set_index("symbol")
        mcap = pd.to_numeric(ov.get("MarketCapitalization"), errors="coerce")
        shares = pd.to_numeric(ov.get("SharesOutstanding"), errors="coerce")
    else:
        mcap = pd.Series(dtype=float)
        shares = pd.Series(dtype=float)

    sym_idx = f.index.get_level_values("symbol")
    mcap_aligned = mcap.reindex(sym_idx).to_numpy()
    shares_aligned = shares.reindex(sym_idx).to_numpy()
    f["_mcap"] = mcap_aligned
    f["_shares"] = shares_aligned

    # When the filing date is known (EDGAR), a quarter is usable the day after it was filed
    # (filings often land after the close); otherwise fall back to period_end + lag.
    lag = pd.Timedelta(days=s.factors.fundamental_publication_lag_days)
    available_from = pd.Series(
        panel.index.get_level_values("fiscalDateEnding") + lag, index=panel.index
    )
    filed_cols = [c for c in panel.columns if c[1] == "filed"]
    if filed_cols:
        filed = panel[filed_cols].apply(_coerce_datetime_ns).max(axis=1) + pd.Timedelta(days=1)
        available_from = filed.fillna(available_from)

    # EDGAR gives point-in-time shares: mcap = shares x price on the availability date,
    # instead of today's market cap for every historical quarter.
    pit_shares = col("bal", "sharesOutstanding")
    if pit_shares.notna().any() and "close" in prices.columns:
        f["_mcap"] = pit_shares * _close_asof(prices, available_from)

    ev = f["_mcap"] + (long_debt.fillna(0) + short_debt.fillna(0) - cash.fillna(0))

    f["book_to_market"] = _safe_div(total_equity, f["_mcap"])
    f["earnings_yield"] = _safe_div(ni_ttm, f["_mcap"])
    f["sales_yield"] = _safe_div(revenue_ttm, f["_mcap"])
    f["fcf_yield"] = _safe_div(fcf_ttm, f["_mcap"])
    f["ebit_to_ev"] = _safe_div(ebit_ttm, ev)
    f["ev_to_sales"] = _safe_div(ev, revenue_ttm)
    f["dividend_yield"] = _safe_div(div_ttm.abs(), f["_mcap"])
    f["payout_ratio"] = _safe_div(div_ttm.abs(), ni_ttm.abs())

    f["roe"] = _safe_div(ni_ttm, total_equity_avg)
    f["roa"] = _safe_div(ni_ttm, total_assets_avg)
    f["roic"] = _safe_div(ebit_ttm, total_assets_avg)
    f["gross_margin"] = _safe_div(gp_ttm, revenue_ttm)
    f["asset_turnover"] = _safe_div(revenue_ttm, total_assets_avg)
    f["accruals"] = _safe_div(
        accruals_q.groupby(level="symbol", group_keys=False).apply(
            lambda x: x.rolling(4, min_periods=2).sum()
        ),
        total_assets_avg,
    )
    f["leverage"] = _safe_div(total_liab, total_assets)
    f["interest_coverage"] = _safe_div(ebit_ttm, int_exp_ttm.abs())

    # growth
    rev_yoy = revenue_ttm / revenue_ttm.groupby(level="symbol").shift(4) - 1.0
    rev_3y = revenue_ttm / revenue_ttm.groupby(level="symbol").shift(12) - 1.0
    eps_q = col("earn", "reportedEPS")
    eps_yoy = eps_q / eps_q.groupby(level="symbol").shift(4) - 1.0
    margin_q = _safe_div(col("inc", "grossProfit"), col("inc", "totalRevenue"))
    margin_trend = margin_q - margin_q.groupby(level="symbol").shift(4)
    asset_growth = total_assets / total_assets.groupby(level="symbol").shift(4) - 1.0
    f["sales_growth_3y"] = rev_3y
    f["eps_growth_yoy"] = eps_yoy
    f["margin_trend_4q"] = margin_trend
    f["asset_growth_neg"] = -asset_growth  # contrarian: low growth = better
    f["capex_to_sales"] = _safe_div(capex_ttm.abs(), revenue_ttm)

    # profitability
    f["gross_profit_to_assets"] = _safe_div(gp_ttm, total_assets_avg)
    f["fcf_to_sales"] = _safe_div(fcf_ttm, revenue_ttm)
    f["earnings_stability"] = (
        -col("earn", "reportedEPS")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(8, min_periods=4).std())
    )
    # Piotroski-like F-score proxy (5 binary signals)
    fs = (
        (ni_ttm > 0).astype(int)
        + (cfo_ttm > 0).astype(int)
        + (cfo_ttm > ni_ttm).astype(int)
        + (rev_yoy > 0).astype(int)
        + (margin_q.groupby(level="symbol").diff() > 0).astype(int)
    )
    f["f_score_proxy"] = fs.astype(float)

    # keep only the public factor columns
    f = f[FUNDAMENTAL_FACTORS]

    # ---- expand quarterly -> daily with publication lag ----
    f = f.reset_index()
    f["available_from"] = available_from.to_numpy()

    daily = _expand_to_daily(prices, f, FUNDAMENTAL_FACTORS)
    return daily


def _close_asof(prices: pd.DataFrame, when: pd.Series) -> pd.Series:
    """Close price per (symbol, fiscalDateEnding) on or before ``when``."""
    left = when.rename("t").reset_index().reset_index()
    left["t"] = _coerce_datetime_ns(left["t"])
    px = prices[["date", "symbol", "close"]].copy()
    px["date"] = _coerce_datetime_ns(px["date"])
    m = pd.merge_asof(
        left.sort_values("t"),
        px.sort_values("date"),
        left_on="t",
        right_on="date",
        by="symbol",
        direction="backward",
    )
    return pd.Series(m.sort_values("index")["close"].to_numpy(), index=when.index)


def _expand_to_daily(
    prices: pd.DataFrame, fundamentals: pd.DataFrame, factor_cols: list[str]
) -> pd.DataFrame:
    """As-of join the latest available fundamentals onto each (date, symbol)."""
    prices = _coerce_symbol_str(prices)
    fundamentals = _coerce_symbol_str(fundamentals)
    idx = (
        prices[["date", "symbol"]]
        .drop_duplicates()
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    idx["date"] = _coerce_datetime_ns(idx["date"])
    if fundamentals.empty:
        return idx.set_index(["date", "symbol"])[[]].reindex(columns=factor_cols, fill_value=np.nan)
    fundamentals["available_from"] = _coerce_datetime_ns(fundamentals["available_from"])
    fundamentals = fundamentals.sort_values(["available_from", "symbol"])
    out = pd.merge_asof(
        idx,
        fundamentals,
        left_on="date",
        right_on="available_from",
        by="symbol",
        direction="backward",
    )
    return out.set_index(["date", "symbol"])[factor_cols].astype(float)


def _empty(prices: pd.DataFrame) -> pd.DataFrame:
    idx = pd.MultiIndex.from_frame(
        prices[["date", "symbol"]].drop_duplicates().sort_values(["symbol", "date"])
    )
    return pd.DataFrame(np.nan, index=idx, columns=FUNDAMENTAL_FACTORS)
