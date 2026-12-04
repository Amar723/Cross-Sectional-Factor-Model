"""Canonical ASX data schemas shared by every source adapter.

Whatever the vendor, adapters emit three tables:

* **prices**: ``date, symbol, open, high, low, close, adj_close, volume``.
  ``close`` is the raw traded price (market cap needs it); ``adj_close`` is
  split- and dividend-adjusted (returns need it).
* **security master**: one row per ``symbol`` (see ``MASTER_COLUMNS``).
* **fundamentals (wide)**: one row per ``symbol x period_end`` with the
  *report date*, the number of months the period covers, and the line items
  the factor pipeline reads. Money is in AUD units (not thousands) and
  ``shares_outstanding`` is in shares (not millions).

Symbols are bare ASX codes (``BHP``), upper-case, with no ``.AU`` / ``.AX``
suffix.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas._libs import NaTType

PRICE_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]

MASTER_COLUMNS = [
    "symbol",
    "name",
    "sector",
    "industry",
    "security_type",
    "isin",
    "currency",
    "listing_date",
    "delisting_date",
    "is_delisted",
    "first_price_date",
    "last_price_date",
]

# Line items the fundamental factors read, under the names ``factors/fundamental.py`` uses.
INCOME_ITEMS = ["totalRevenue", "grossProfit", "ebit", "netIncome", "interestExpense"]
BALANCE_ITEMS = [
    "totalAssets",
    "totalShareholderEquity",
    "totalLiabilities",
    "shortLongTermDebtTotal",
    "longTermDebt",
    "cashAndCashEquivalentsAtCarryingValue",
]
CASHFLOW_ITEMS = ["operatingCashflow", "capitalExpenditures", "dividendPayout"]
EARNINGS_ITEMS = ["reportedEPS"]

# Flows accumulate over the period, so a full-year figure has to be split into
# halves. Stocks (balance sheet, share count) are snapshots and do not.
FLOW_ITEMS = INCOME_ITEMS + CASHFLOW_ITEMS + EARNINGS_ITEMS
STOCK_ITEMS = [*BALANCE_ITEMS, "shares_outstanding"]
ALL_ITEMS = FLOW_ITEMS + STOCK_ITEMS

WIDE_KEYS = ["symbol", "period_end", "report_date", "period_months"]
WIDE_COLUMNS = [*WIDE_KEYS, "currency", *ALL_ITEMS]

FREQUENCY_BY_MONTHS = {3: "quarterly", 6: "semiannual", 12: "annual"}
PERIODS_PER_YEAR = {"quarterly": 4, "semiannual": 2, "annual": 1}

_SUFFIX = re.compile(r"\.(AU|AX|ASX)$", re.IGNORECASE)


def normalise_symbol(raw: object) -> str:
    """``'bhp.au'`` / ``'BHP.AX'`` / ``' BHP '`` -> ``'BHP'``."""
    return _SUFFIX.sub("", str(raw).strip()).upper()


def to_float(value: object) -> float:
    """Vendor numbers arrive as strings, ``None``, ``'NA'`` or ``''``."""
    if value is None:
        return float("nan")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def to_timestamp(value: object) -> pd.Timestamp | NaTType:
    """Parse a vendor date; anything unparseable (``'0000-00-00'``) is ``NaT``."""
    if value is None or value == "":
        return pd.NaT
    try:
        ts = pd.Timestamp(str(value))
    except (ValueError, TypeError):
        return pd.NaT
    return ts.tz_localize(None) if ts.tzinfo else ts


def empty_prices() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in PRICE_COLUMNS})


def coerce_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce dtypes and drop rows a backtest cannot use."""
    if df.empty:
        return empty_prices()
    out = df.copy()
    out["symbol"] = out["symbol"].map(normalise_symbol)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out.columns else np.nan
    if "adj_close" not in df.columns:
        out["adj_close"] = out["close"]
    out["adj_close"] = out["adj_close"].fillna(out["close"])
    out = out.dropna(subset=["date", "close"])
    out = out[(out["close"] > 0) & (out["volume"].fillna(0) >= 0)]
    out["volume"] = out["volume"].fillna(0.0)
    out = out.drop_duplicates(["symbol", "date"], keep="last")
    return out[PRICE_COLUMNS].sort_values(["symbol", "date"]).reset_index(drop=True)
