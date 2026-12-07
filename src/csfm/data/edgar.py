"""SEC EDGAR XBRL ``companyfacts`` -> point-in-time quarterly fundamentals.

Writes the same ``overview/income/balance/cashflow/earnings`` tables the Alpha
Vantage client did, plus a ``filed`` column: the date the 10-Q/10-K actually
hit EDGAR. :mod:`csfm.factors.fundamental` uses it as the availability date
instead of the ``period_end + 90d`` guess.

Point-in-time rules:

* For each period, the *earliest* filing that reported it wins, so later
  restatements never leak backwards.
* 10-Qs report cash flows year-to-date and nobody reports Q4 directly, so
  quarters are derived by differencing consecutive YTD values (FY - 9M = Q4).
* Share counts and EPS are split-adjusted to today's basis (yfinance splits) so
  they line up with yfinance's split-adjusted ``close``.

Free, no key, 10 req/s limit. SEC asks for a contact in the User-Agent: set
``SEC_USER_AGENT="your-name your@email"`` to identify yourself.
"""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ..config import Settings
from ..logging_setup import get_logger
from .store import ensure_dirs, write_parquet_partitioned
from .universe import universe_symbols

log = get_logger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT"}

# (table, AV-compatible column) -> us-gaap tags in priority order; later tags fill gaps.
DURATION_TAGS: dict[tuple[str, str], list[str]] = {
    ("income", "totalRevenue"): [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    ("income", "costOfRevenue"): ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    ("income", "grossProfit"): ["GrossProfit"],
    ("income", "ebit"): ["OperatingIncomeLoss"],
    ("income", "netIncome"): ["NetIncomeLoss", "ProfitLoss"],
    ("income", "interestExpense"): [
        "InterestExpense",
        "InterestExpenseNonoperating",
        "InterestExpenseDebt",
    ],
    ("cashflow", "operatingCashflow"): [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    ("cashflow", "capitalExpenditures"): ["PaymentsToAcquirePropertyPlantAndEquipment"],
    ("cashflow", "dividendPayout"): ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    ("earnings", "reportedEPS"): ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
}
INSTANT_TAGS: dict[tuple[str, str], list[str]] = {
    ("balance", "totalAssets"): ["Assets"],
    ("balance", "totalShareholderEquity"): [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    ("balance", "totalLiabilities"): ["Liabilities"],
    ("balance", "longTermDebt"): ["LongTermDebtNoncurrent", "LongTermDebt"],
    # fundamental.py adds this to longTermDebt for EV, so it holds the *current* debt only.
    ("balance", "shortLongTermDebtTotal"): [
        "DebtCurrent",
        "LongTermDebtCurrent",
        "ShortTermBorrowings",
    ],
    ("balance", "cashAndCashEquivalentsAtCarryingValue"): [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
}
TABLES = ["income", "balance", "cashflow", "earnings"]
COLUMNS = {
    t: [c for (tt, c) in [*DURATION_TAGS, *INSTANT_TAGS] if tt == t]
    + (["sharesOutstanding"] if t == "balance" else [])
    for t in TABLES
}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class EdgarClient:
    def __init__(self) -> None:
        self._session = requests.Session()
        ua = os.environ.get("SEC_USER_AGENT", "csfm-research contact@example.com")
        self._session.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self._last = 0.0

    @retry(
        reraise=True,
        retry=retry_if_exception_type(requests.RequestException),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
    )
    def get_json(self, url: str) -> dict[str, Any] | None:
        time.sleep(max(0.0, 0.12 - (time.time() - self._last)))  # SEC cap is 10 req/s
        self._last = time.time()
        resp = self._session.get(url, timeout=60)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    def ticker_to_cik(self) -> dict[str, int]:
        payload = self.get_json(TICKERS_URL) or {}
        return {r["ticker"].upper(): int(r["cik_str"]) for r in payload.values()}


# ---------------------------------------------------------------------------
# companyfacts -> quarterly tables
# ---------------------------------------------------------------------------


def _facts(payload: dict[str, Any], tag: str, unit: str, taxonomy: str = "us-gaap") -> pd.DataFrame:
    rows = payload.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["form"].isin(FORMS)].copy()
    for c in ("start", "end", "filed"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.sort_values("filed", kind="stable")


def _quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Duration facts -> one 3-month value per period end, with the date it became public."""
    if df.empty or "start" not in df.columns:
        return pd.DataFrame(columns=["end", "val", "filed"])
    df = df.dropna(subset=["start", "end"]).drop_duplicates(["start", "end"], keep="first")
    days = (df["end"] - df["start"]).dt.days
    direct = df.loc[days.between(80, 100), ["end", "val", "filed"]]
    # YTD chains share a start date: Q2 = 6M - 3M, Q3 = 9M - 6M, Q4 = FY - 9M.
    df = df.sort_values(["start", "end"])
    prev = df.groupby("start")[["end", "val", "filed"]].shift()
    ok = (df["end"] - prev["end"]).dt.days.between(80, 100)
    derived = pd.DataFrame(
        {
            "end": df.loc[ok, "end"],
            "val": df.loc[ok, "val"] - prev.loc[ok, "val"],
            "filed": pd.concat([df["filed"], prev["filed"]], axis=1).max(axis=1)[ok],
        }
    )
    out = pd.concat([direct, derived]).sort_values("filed", kind="stable")
    return out.drop_duplicates("end", keep="first")  # direct 3M value beats a derived one


def _instant(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["end", "val", "filed"])
    return df.drop_duplicates("end", keep="first")[["end", "val", "filed"]]


def _concept(payload: dict[str, Any], tags: list[str], unit: str, instant: bool) -> pd.DataFrame:
    parts = [(_instant if instant else _quarterly)(_facts(payload, t, unit)) for t in tags]
    out = pd.concat(parts, ignore_index=True)  # stable order: earlier tags win per end date
    return out.drop_duplicates("end", keep="first").set_index("end")


def _split_factor(splits: pd.Series, when: pd.Series) -> np.ndarray:
    """Product of split ratios strictly after each date (raw -> today's share basis)."""
    if splits.empty:
        return np.ones(len(when))
    sp = splits.sort_index()
    # cumulative product from the end: factor after date d = prod(ratios with split_date > d)
    tail = sp[::-1].cumprod()[::-1]
    idx = np.searchsorted(sp.index.to_numpy(), when.to_numpy(), side="right")
    return np.append(tail.to_numpy(), 1.0)[idx]


def parse_companyfacts(
    symbol: str, payload: dict[str, Any], splits: pd.Series | None = None
) -> dict[str, pd.DataFrame]:
    """Turn one companyfacts payload into the five AV-shaped tables."""
    splits = splits if splits is not None else pd.Series(dtype=float)
    assets = _concept(payload, ["Assets"], "USD", instant=True)
    if assets.empty:
        return {}
    ends = assets.index.sort_values()  # balance-sheet dates == the company's quarter ends

    tables: dict[str, pd.DataFrame] = {}
    for t in TABLES:
        cols: dict[str, pd.Series] = {}
        filed: list[pd.Series] = []
        specs = [(k, v, False) for k, v in DURATION_TAGS.items()] + [
            (k, v, True) for k, v in INSTANT_TAGS.items()
        ]
        for (tt, col), tags, instant in specs:
            if tt != t:
                continue
            unit = "USD/shares" if col == "reportedEPS" else "USD"
            c = _concept(payload, tags, unit, instant).reindex(ends)
            cols[col] = c["val"].astype(float)
            filed.append(pd.to_datetime(c["filed"]))  # all-NaN (missing tag) comes back as object
        df = pd.DataFrame(cols, index=ends)
        df["filed"] = pd.concat(filed, axis=1).max(axis=1)
        tables[t] = df

    inc = tables["income"]
    inc["grossProfit"] = inc["grossProfit"].fillna(inc["totalRevenue"] - inc["costOfRevenue"])
    bal = tables["balance"]
    bal["totalLiabilities"] = bal["totalLiabilities"].fillna(
        bal["totalAssets"] - bal["totalShareholderEquity"]
    )

    # Cover-page shares (summed across share classes per filing), as of each balance-sheet filing.
    dei = _facts(payload, "EntityCommonStockSharesOutstanding", "shares", taxonomy="dei")
    if not dei.empty and bal["filed"].notna().any():
        per_filing = dei.groupby("accn").agg(
            end=("end", "max"), val=("val", "sum"), filed=("filed", "max")
        )
        per_filing["val"] *= _split_factor(splits, per_filing["end"])
        per_filing = per_filing.sort_values("filed")
        left = bal["filed"].reset_index().dropna(subset=["filed"]).sort_values("filed")
        m = pd.merge_asof(left, per_filing[["filed", "val"]], on="filed", direction="backward")
        bal["sharesOutstanding"] = m.set_index("end")["val"].reindex(bal.index)
    else:
        bal["sharesOutstanding"] = np.nan

    earn = tables["earnings"]
    earn["reportedEPS"] = earn["reportedEPS"] / _split_factor(splits, earn.index.to_series())

    out: dict[str, pd.DataFrame] = {}
    for t, df in tables.items():
        df = df.reindex(columns=[*COLUMNS[t], "filed"])
        df = df.dropna(subset=COLUMNS[t], how="all").rename_axis("fiscalDateEnding").reset_index()
        df.insert(0, "symbol", symbol)
        df["frequency"] = "quarterly"
        out[t] = df
    latest_shares = bal["sharesOutstanding"].dropna()
    out["overview"] = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "SharesOutstanding": float(latest_shares.iloc[-1])
                if len(latest_shares)
                else np.nan,
                "MarketCapitalization": np.nan,  # value factors use point-in-time shares x price instead
                "asof_date": pd.Timestamp(date.today()),
            }
        ]
    )
    return out


# ---------------------------------------------------------------------------
# ingestion
# ---------------------------------------------------------------------------


def _yf_splits(symbol: str) -> pd.Series:
    import yfinance as yf

    try:
        sp = yf.Ticker(symbol).splits
    except Exception as e:  # delisted names often 404 on yfinance
        log.warning("No split history for %s (%s); assuming none.", symbol, e)
        return pd.Series(dtype=float)
    if sp is None or sp.empty:
        return pd.Series(dtype=float)
    sp.index = pd.DatetimeIndex(sp.index).tz_localize(None)
    return sp[sp > 0].astype(float)


def ingest_edgar(s: Settings, limit: int | None = None, chunk: int = 50) -> int:
    """Pull companyfacts for every universe symbol with a CIK. Returns symbols written."""
    ensure_dirs(s)
    client = EdgarClient()
    cik = client.ticker_to_cik()
    syms = [x for x in universe_symbols(s) if x != s.universe.benchmark_symbol]
    syms = syms[:limit] if limit else syms
    # shortcut: SEC's ticker map only has *current* tickers, so delisted names get no fundamentals.
    todo = [
        (x, cik[x.upper().replace(".", "-")]) for x in syms if x.upper().replace(".", "-") in cik
    ]
    log.info("EDGAR: %d/%d universe symbols have a CIK", len(todo), len(syms))

    out_dir = Path(s.data.fundamentals_dir)
    written = 0
    for i in range(0, len(todo), chunk):
        frames: dict[str, list[pd.DataFrame]] = {}
        for sym, c in todo[i : i + chunk]:
            try:
                payload = client.get_json(FACTS_URL.format(cik=c))
            except requests.RequestException as e:
                log.warning("EDGAR fetch failed for %s: %s", sym, e)
                continue
            if not payload:
                continue
            for name, df in parse_companyfacts(sym, payload, _yf_splits(sym)).items():
                if not df.empty:
                    frames.setdefault(name, []).append(df)
            written += 1
        for name, dfs in frames.items():
            write_parquet_partitioned(pd.concat(dfs, ignore_index=True), out_dir / name, ["symbol"])
        log.info("EDGAR: %d/%d symbols done", min(i + chunk, len(todo)), len(todo))
    return written
