"""Fundamental factors -- value, quality, growth, profitability.

Computed from statements (income, balance, cashflow, earnings) and a daily
point-in-time market cap (or, without one, an ``OVERVIEW`` snapshot). The ``period_end + publication_lag_days`` convention
(see ``Settings.factors.fundamental_publication_lag_days``) prevents
look-ahead bias: a value is only available from
``fiscalDateEnding + 90 days`` onward. With ``factors.use_report_dates`` a
row's own report date replaces that fixed lag.

The output is a long-form DataFrame indexed by ``(date, symbol)``,
forward-filled within each symbol so the daily price calendar can join
on it directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings
from ..data.asx.fundamentals import availability_date
from ..data.asx.schema import PERIODS_PER_YEAR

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


# Private columns carried through the daily expansion for the point-in-time market-cap path.
PIT_NUMERATORS = [
    "_equity",
    "_ni_ttm",
    "_rev_ttm",
    "_fcf_ttm",
    "_ebit_ttm",
    "_div_ttm",
    "_net_debt",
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


def _quarterly_long(stmt_df: pd.DataFrame, name: str, frequency: str = "quarterly") -> pd.DataFrame:
    """Pivot a statement frame to ``(symbol, fiscalDateEnding) -> {col: value}``.

    ``frequency`` is the cadence to keep: ``quarterly``, ``semiannual`` or ``annual``.
    """
    if stmt_df.empty:
        return pd.DataFrame()
    q = _coerce_symbol_str(stmt_df)
    q = q[q["frequency"] == frequency].copy()
    if q.empty:
        return pd.DataFrame()
    q["fiscalDateEnding"] = pd.to_datetime(q["fiscalDateEnding"], errors="coerce")
    q = q.dropna(subset=["fiscalDateEnding"])
    q = q.sort_values(["symbol", "fiscalDateEnding"])
    q = q.drop_duplicates(["symbol", "fiscalDateEnding"], keep="last")
    q = q.set_index(["symbol", "fiscalDateEnding"])
    return q


def _ttm(group: pd.DataFrame, col: str, ppy: int = 4, min_p: int = 2) -> pd.Series:
    """Trailing twelve months sum (``ppy`` periods) per symbol."""
    if col not in group.columns:
        return pd.Series(np.nan, index=group.index)
    return (
        group[col]
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )


def _ttm_avg(group: pd.DataFrame, col: str, ppy: int = 4, min_p: int = 2) -> pd.Series:
    if col not in group.columns:
        return pd.Series(np.nan, index=group.index)
    return (
        group[col]
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).mean())
    )


def compute_fundamental_factors(
    s: Settings,
    overview: pd.DataFrame,
    income: pd.DataFrame,
    balance: pd.DataFrame,
    cashflow: pd.DataFrame,
    earnings: pd.DataFrame,
    prices: pd.DataFrame,
    mcap_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the 25 fundamental factors at statement granularity, then expand to daily.

    The expansion uses a forward-asof on (symbol, date) so a statement becomes
    available on its report date (``factors.use_report_dates``) or, failing
    that, ``publication_lag_days`` after period end, and persists until the
    next statement publishes. ``factors.statement_frequency`` picks quarterly,
    semiannual or annual statements and sets the TTM and year-on-year windows.

    ``mcap_daily`` (``date, symbol, mcap``) is a point-in-time market cap. When
    given, the seven market-cap-dependent ratios are formed on each trading day
    from that day's market cap. Without it they fall back to the single
    ``OVERVIEW`` snapshot, which looks ahead (QSM-18).
    """
    freq = s.factors.statement_frequency
    ppy = PERIODS_PER_YEAR[freq]
    min_p = min(2, ppy)
    prices = _coerce_symbol_str(prices)
    overview = _coerce_symbol_str(overview)
    income = _coerce_symbol_str(income)
    balance = _coerce_symbol_str(balance)
    cashflow = _coerce_symbol_str(cashflow)
    earnings = _coerce_symbol_str(earnings)

    if income.empty or balance.empty:
        return _empty(prices)

    inc = _quarterly_long(income, "income", freq)
    bal = _quarterly_long(balance, "balance", freq)
    cf = _quarterly_long(cashflow, "cashflow", freq)
    earn = _quarterly_long(earnings, "earnings", freq)

    # Align to (symbol, fiscalDateEnding).
    panel = pd.concat({"inc": inc, "bal": bal, "cf": cf, "earn": earn}, axis=1)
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
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    gp_ttm = (
        col("inc", "grossProfit")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    ebit_ttm = (
        col("inc", "ebit")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    ni_ttm = (
        col("inc", "netIncome")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    int_exp_ttm = (
        col("inc", "interestExpense")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    cfo_ttm = (
        col("cf", "operatingCashflow")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    capex_ttm = (
        col("cf", "capitalExpenditures")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    div_ttm = (
        col("cf", "dividendPayout")
        .groupby(level="symbol", group_keys=False)
        .apply(lambda x: x.rolling(ppy, min_periods=min_p).sum())
    )
    fcf_ttm = cfo_ttm - capex_ttm.abs()

    # Balance-sheet items (point-in-time).
    total_assets = col("bal", "totalAssets")
    total_assets_avg = total_assets.groupby(level="symbol", group_keys=False).apply(
        lambda x: x.rolling(ppy, min_periods=min_p).mean()
    )
    total_equity = col("bal", "totalShareholderEquity")
    total_equity_avg = total_equity.groupby(level="symbol", group_keys=False).apply(
        lambda x: x.rolling(ppy, min_periods=min_p).mean()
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
        none = pd.Series(np.nan, index=ov.index)
        mcap = pd.to_numeric(ov.get("MarketCapitalization", none), errors="coerce")
        shares = pd.to_numeric(ov.get("SharesOutstanding", none), errors="coerce")
    else:
        mcap = pd.Series(dtype=float)
        shares = pd.Series(dtype=float)

    sym_idx = f.index.get_level_values("symbol")
    mcap_aligned = mcap.reindex(sym_idx).to_numpy()
    shares_aligned = shares.reindex(sym_idx).to_numpy()
    f["_mcap"] = mcap_aligned
    f["_shares"] = shares_aligned

    net_debt = long_debt.fillna(0) + short_debt.fillna(0) - cash.fillna(0)
    ev = f["_mcap"] + net_debt

    f["book_to_market"] = _safe_div(total_equity, f["_mcap"])
    f["earnings_yield"] = _safe_div(ni_ttm, f["_mcap"])
    f["sales_yield"] = _safe_div(revenue_ttm, f["_mcap"])
    f["fcf_yield"] = _safe_div(fcf_ttm, f["_mcap"])
    f["ebit_to_ev"] = _safe_div(ebit_ttm, ev)
    f["ev_to_sales"] = _safe_div(ev, revenue_ttm)
    f["dividend_yield"] = _safe_div(div_ttm.abs(), f["_mcap"])
    f["payout_ratio"] = _safe_div(div_ttm.abs(), ni_ttm.abs())
    # Numerators of the market-cap ratios, kept so they can be re-divided each day
    # by a point-in-time market cap instead of the single OVERVIEW snapshot.
    f["_equity"] = total_equity
    f["_ni_ttm"] = ni_ttm
    f["_rev_ttm"] = revenue_ttm
    f["_fcf_ttm"] = fcf_ttm
    f["_ebit_ttm"] = ebit_ttm
    f["_div_ttm"] = div_ttm.abs()
    f["_net_debt"] = net_debt

    f["roe"] = _safe_div(ni_ttm, total_equity_avg)
    f["roa"] = _safe_div(ni_ttm, total_assets_avg)
    f["roic"] = _safe_div(ebit_ttm, total_assets_avg)
    f["gross_margin"] = _safe_div(gp_ttm, revenue_ttm)
    f["asset_turnover"] = _safe_div(revenue_ttm, total_assets_avg)
    f["accruals"] = _safe_div(
        accruals_q.groupby(level="symbol", group_keys=False).apply(
            lambda x: x.rolling(ppy, min_periods=min_p).sum()
        ),
        total_assets_avg,
    )
    f["leverage"] = _safe_div(total_liab, total_assets)
    f["interest_coverage"] = _safe_div(ebit_ttm, int_exp_ttm.abs())

    # growth
    rev_yoy = revenue_ttm / revenue_ttm.groupby(level="symbol").shift(ppy) - 1.0
    rev_3y = revenue_ttm / revenue_ttm.groupby(level="symbol").shift(3 * ppy) - 1.0
    eps_q = col("earn", "reportedEPS")
    eps_yoy = eps_q / eps_q.groupby(level="symbol").shift(ppy) - 1.0
    margin_q = _safe_div(col("inc", "grossProfit"), col("inc", "totalRevenue"))
    margin_trend = margin_q - margin_q.groupby(level="symbol").shift(ppy)
    asset_growth = total_assets / total_assets.groupby(level="symbol").shift(ppy) - 1.0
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
        .apply(lambda x: x.rolling(2 * ppy, min_periods=ppy).std())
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

    # keep the public factor columns plus the private numerators
    f = f[FUNDAMENTAL_FACTORS + PIT_NUMERATORS]
    # A statement is usable once every part of it is out, so take the latest report date.
    reported = [
        pd.to_datetime(panel[(k, "reportedDate")], errors="coerce")
        for k in ("inc", "bal", "cf", "earn")
        if (k, "reportedDate") in panel.columns
    ]
    f["reportedDate"] = pd.concat(reported, axis=1).max(axis=1) if reported else pd.NaT

    # ---- expand statements -> daily at each row's availability date ----
    f = f.reset_index()
    f["available_from"] = availability_date(f["fiscalDateEnding"], f["reportedDate"], s)

    daily = _expand_to_daily(prices, f, FUNDAMENTAL_FACTORS + PIT_NUMERATORS)
    if mcap_daily is not None:
        daily = _apply_daily_value_ratios(daily, mcap_daily)
    return daily[FUNDAMENTAL_FACTORS]


def _apply_daily_value_ratios(daily: pd.DataFrame, mcap_daily: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the market-cap ratios each day from that day's point-in-time market cap."""
    m = mcap_daily[["date", "symbol", "mcap"]].copy()
    m["symbol"] = m["symbol"].astype(str)
    m["date"] = _coerce_datetime_ns(m["date"])
    mc = m.drop_duplicates(["date", "symbol"], keep="last").set_index(["date", "symbol"])["mcap"]
    mc = mc.reindex(daily.index)
    mc = mc.where(mc > 0)
    ev = mc + daily["_net_debt"].fillna(0.0)
    out = daily.copy()
    out["book_to_market"] = _safe_div(daily["_equity"], mc)
    out["earnings_yield"] = _safe_div(daily["_ni_ttm"], mc)
    out["sales_yield"] = _safe_div(daily["_rev_ttm"], mc)
    out["fcf_yield"] = _safe_div(daily["_fcf_ttm"], mc)
    out["ebit_to_ev"] = _safe_div(daily["_ebit_ttm"], ev)
    out["ev_to_sales"] = _safe_div(ev, daily["_rev_ttm"])
    out["dividend_yield"] = _safe_div(daily["_div_ttm"], mc)
    return out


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
