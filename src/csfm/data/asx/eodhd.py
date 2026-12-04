"""EODHD adapter for ASX prices, security master and report-dated fundamentals.

Why EODHD: one API serves ASX end-of-day prices, fundamentals with a
``filing_date`` on every statement, and delisted tickers that keep their
history. Why it is still a *candidate* (QSM-2): nothing here has been run
against live ASX responses. The ASX exchange code (``eodhd.exchange_code``,
default ``AU``) comes from EODHD's public exchange page. EODHD's documentation
does not document a delisting date, and does not say how half-yearly reporters
appear. The parsers below therefore never raise on missing fields, take the
delisting date from the last traded day, and infer reporting cadence from the
spacing of period ends.
``csfm data audit`` is the check that decides whether the data is usable.

Network access is isolated in :class:`EodhdClient`; everything else is a pure
function over JSON payloads and is unit-tested with fixtures.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from pandas._libs import NaTType

from ...config import Settings
from ...logging_setup import get_logger
from .schema import (
    ALL_ITEMS,
    MASTER_COLUMNS,
    PRICE_COLUMNS,
    WIDE_COLUMNS,
    coerce_prices,
    empty_prices,
    normalise_symbol,
    to_float,
    to_timestamp,
)

log = get_logger(__name__)

# canonical item -> vendor keys, in order of preference
INCOME_MAP = {
    "totalRevenue": ["totalRevenue"],
    "grossProfit": ["grossProfit"],
    "ebit": ["ebit", "operatingIncome"],
    "netIncome": ["netIncome"],
    "interestExpense": ["interestExpense"],
}
BALANCE_MAP = {
    "totalAssets": ["totalAssets"],
    "totalShareholderEquity": ["totalStockholderEquity"],
    "totalLiabilities": ["totalLiab"],
    "shortLongTermDebtTotal": ["shortLongTermDebtTotal", "shortTermDebt"],
    "longTermDebt": ["longTermDebt", "longTermDebtTotal"],
    "cashAndCashEquivalentsAtCarryingValue": ["cash", "cashAndEquivalents"],
}
CASHFLOW_MAP = {
    "operatingCashflow": ["totalCashFromOperatingActivities"],
    "capitalExpenditures": ["capitalExpenditures"],
    "dividendPayout": ["dividendsPaid"],
}
STATEMENTS = (
    ("Income_Statement", INCOME_MAP),
    ("Balance_Sheet", BALANCE_MAP),
    ("Cash_Flow", CASHFLOW_MAP),
)
SHARES_MATCH_TOLERANCE_DAYS = 15


class EodhdError(RuntimeError):
    """Any non-retryable failure talking to EODHD (bad key, plan limit, bad response)."""


class EodhdNotFoundError(EodhdError):
    """HTTP 404: unknown ticker, or an exchange code EODHD does not recognise."""


# ---------------------------------------------------------------------------
# HTTP client (the only part that touches the network)
# ---------------------------------------------------------------------------


class EodhdClient:
    def __init__(self, s: Settings, session: Any | None = None) -> None:
        self.cfg = s.eodhd
        self.cache_dir = Path(s.data.cache_dir) / "eodhd"
        self.session = session or requests.Session()
        self._last_call = 0.0

    # -- caching ----------------------------------------------------------

    def _cache_path(self, kind: str, key: str) -> Path:
        return self.cache_dir / kind / f"{key}.json"

    def _fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        age_days = (time.time() - path.stat().st_mtime) / 86400.0
        return age_days <= self.cfg.cache_ttl_days

    # -- transport --------------------------------------------------------

    def _throttle(self) -> None:
        wait = self.cfg.min_interval_seconds - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _get(self, path: str, params: dict[str, Any]) -> bytes:
        key = self.cfg.api_key
        if not key:
            raise EodhdError(f"{self.cfg.api_key_env} is not set; add your EODHD API token.")
        url = f"{self.cfg.base_url.rstrip('/')}/{path.lstrip('/')}"
        query = {**params, "api_token": key, "fmt": "json"}
        last_error: Exception | None = None
        for attempt in range(1, self.cfg.retry_attempts + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=query, timeout=self.cfg.timeout_seconds)
            except requests.RequestException as e:
                last_error = e
            else:
                code = resp.status_code
                if code in (404, 422):  # EODHD answers 422 for a symbol with no fundamentals
                    raise EodhdNotFoundError(f"{code} for {path}")
                if code in (401, 402, 403):
                    raise EodhdError(f"HTTP {code} for {path}: check API key and plan")
                if code == 429 or code >= 500:
                    last_error = EodhdError(f"HTTP {code} for {path}")
                elif code >= 400:
                    raise EodhdError(f"HTTP {code} for {path}")
                else:
                    return resp.content
            time.sleep(self.cfg.retry_backoff_seconds * attempt)
        raise EodhdError(f"gave up on {path} after {self.cfg.retry_attempts} tries: {last_error}")

    def _get_json(self, kind: str, key: str, path: str, params: dict[str, Any]) -> Any:
        cache = self._cache_path(kind, key)
        if self._fresh(cache):
            return json.loads(cache.read_bytes())
        body = self._get(path, params)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(body)
        return json.loads(body)

    # -- endpoints --------------------------------------------------------

    def symbol_list(self, delisted: bool) -> list[dict[str, Any]]:
        ex = self.cfg.exchange_code
        tag = "delisted" if delisted else "active"
        rows = self._get_json(
            "symbols",
            f"{ex}_{tag}",
            f"exchange-symbol-list/{ex}",
            {"delisted": 1 if delisted else 0},
        )
        return rows if isinstance(rows, list) else []

    def eod(
        self, code: str, start: str | None = None, end: str | None = None
    ) -> list[dict[str, Any]]:
        ex = self.cfg.exchange_code
        params: dict[str, Any] = {"period": "d", "order": "a"}
        if start:
            params["from"] = start
        if end:
            params["to"] = end
        key = f"{code}_{start or 'all'}_{end or 'all'}"
        ticker = code if "." in code else f"{code}.{ex}"  # "AXSO.INDX" is already a full ticker
        rows = self._get_json("eod", key, f"eod/{ticker}", params)
        return rows if isinstance(rows, list) else []

    def fundamentals(self, code: str) -> dict[str, Any]:
        ex = self.cfg.exchange_code
        payload = self._get_json("fundamentals", code, f"v1.1/fundamentals/{code}.{ex}", {})
        return payload if isinstance(payload, dict) else {}


# ---------------------------------------------------------------------------
# Pure parsers
# ---------------------------------------------------------------------------


def parse_symbol_list(rows: list[dict[str, Any]], *, delisted: bool) -> pd.DataFrame:
    """``exchange-symbol-list`` rows -> ``symbol, name, security_type, isin, currency, is_delisted``."""
    out = [
        {
            "symbol": normalise_symbol(r.get("Code")),
            "name": r.get("Name"),
            "security_type": (r.get("Type") or "").strip(),
            "isin": r.get("Isin"),
            "currency": r.get("Currency"),
            "is_delisted": delisted,
        }
        for r in rows
        if r.get("Code")
    ]
    cols = ["symbol", "name", "security_type", "isin", "currency", "is_delisted"]
    return pd.DataFrame(out, columns=cols)


def parse_eod(code: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """EODHD daily bars -> the repo price schema.

    ``close`` stays the raw traded price; ``adjusted_close`` (split and
    dividend adjusted) becomes ``adj_close``. EODHD adjusts ``volume`` for
    splits only, which matters for traded-value maths (see ``universe.py``).
    """
    if not rows:
        return empty_prices()
    frame = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "date": frame.get("date"),
            "symbol": normalise_symbol(code),
            "open": frame.get("open"),
            "high": frame.get("high"),
            "low": frame.get("low"),
            "close": frame.get("close"),
            "adj_close": frame.get("adjusted_close", frame.get("close")),
            "volume": frame.get("volume"),
        }
    )
    return coerce_prices(out[PRICE_COLUMNS])


def _entries(obj: Any) -> Iterator[dict[str, Any]]:
    """EODHD returns some collections as ``{"0": {...}}`` and others as lists."""
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, dict):
                yield v
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, dict):
                yield v


def _pick(entry: dict[str, Any], keys: list[str]) -> float:
    for k in keys:
        if k in entry:
            val = to_float(entry[k])
            if val == val:  # not NaN
                return val
    return float("nan")


def infer_period_months(period_ends: list[pd.Timestamp | NaTType]) -> int:
    """Cadence of a vendor's 'quarterly' collection from the gaps between period ends.

    ASX companies mostly report half-yearly, so a collection labelled
    "quarterly" can hold six-month periods. The median gap picks the nearer of
    3 or 6 months. A collection can't hold twelve-month periods, so a
    year-long gap means a series of first-half figures only (6). With fewer
    than two entries the default is 3.
    """
    ends = sorted({pd.Timestamp(p) for p in period_ends if pd.notna(p)})
    if len(ends) < 2:
        return 3
    gaps = pd.Series(ends).diff().dropna().dt.days.median()
    months = gaps / 30.44
    return min((3, 6), key=lambda m: abs(m - months))


@dataclass
class FundamentalsParse:
    master: dict[str, Any]
    wide: pd.DataFrame
    cadence_months: int


def _master_row(code: str, general: dict[str, Any]) -> dict[str, Any]:
    sector = general.get("GicSector") or general.get("Sector")
    industry = (
        general.get("GicSubIndustry") or general.get("GicIndustry") or general.get("Industry")
    )
    delisted = general.get("IsDelisted")
    row: dict[str, Any] = dict.fromkeys(MASTER_COLUMNS)
    row.update(
        symbol=normalise_symbol(code),
        name=general.get("Name"),
        sector=sector or "Unknown",
        industry=industry or "",
        security_type=(general.get("Type") or "").strip(),
        isin=general.get("ISIN") or general.get("Isin"),
        currency=general.get("CurrencyCode"),
        listing_date=to_timestamp(general.get("IPODate")),
        is_delisted=bool(delisted) if delisted is not None else None,
    )
    return row


def _statement_rows(
    financials: dict[str, Any], collection: str, period_months: int
) -> pd.DataFrame:
    """One wide frame for a collection ('quarterly' or 'yearly') across the three statements."""
    per_period: dict[pd.Timestamp, dict[str, Any]] = {}
    filings: dict[pd.Timestamp, list[pd.Timestamp]] = {}
    for stmt_name, mapping in STATEMENTS:
        stmt = financials.get(stmt_name) or {}
        block_currency = stmt.get("currency_symbol")
        for entry in _entries(stmt.get(collection)):
            pe = to_timestamp(entry.get("date"))
            if pd.isna(pe):
                continue
            row = per_period.setdefault(pe, {"currency": block_currency})
            if not row.get("currency"):
                row["currency"] = entry.get("currency_symbol") or block_currency
            for canon, keys in mapping.items():
                row[canon] = _pick(entry, keys)
            fd = to_timestamp(entry.get("filing_date"))
            # EODHD fills ASX filing_date with the period end (84% of rows in a 50-name sample)
            if pd.notna(fd) and fd > pe:
                filings.setdefault(pe, []).append(fd)
    rows = []
    for pe, row in per_period.items():
        # Usable only once every statement is out, so take the latest filing.
        row["report_date"] = max(filings[pe]) if pe in filings else pd.NaT
        row["period_end"] = pe
        row["period_months"] = period_months
        rows.append(row)
    return pd.DataFrame(rows)


def _attach_eps(wide: pd.DataFrame, earnings: dict[str, Any], collection: str) -> pd.DataFrame:
    source = earnings.get("Annual") if collection == "yearly" else earnings.get("History")
    eps: dict[pd.Timestamp, float] = {}
    announced: dict[pd.Timestamp, pd.Timestamp] = {}
    for entry in _entries(source):
        pe = to_timestamp(entry.get("date"))
        if pd.notna(pe):
            eps[pe] = to_float(entry.get("epsActual"))
    # Earnings.Annual carries no reportDate; History holds the dates for full years too.
    for entry in _entries(earnings.get("History")):
        pe = to_timestamp(entry.get("date"))
        if pd.isna(pe):
            continue
        rd = to_timestamp(entry.get("reportDate"))
        if pd.notna(rd) and rd > pe:
            announced[pe] = rd
    wide = wide.copy()
    wide["reportedEPS"] = wide["period_end"].map(eps)
    # An announcement date is the fallback when no statement carried a filing date.
    fallback = pd.to_datetime(wide["period_end"].map(announced))
    wide["report_date"] = pd.to_datetime(wide["report_date"]).fillna(fallback)
    return wide


def _attach_shares(wide: pd.DataFrame, payload: dict[str, Any], collection: str) -> pd.DataFrame:
    block = payload.get("outstandingShares") or {}
    source = block.get("annual" if collection == "yearly" else "quarterly")
    pts = []
    for entry in _entries(source):
        d = to_timestamp(entry.get("date") or entry.get("dateFormatted"))
        shares = to_float(entry.get("shares"))
        if shares != shares:
            mln = to_float(entry.get("sharesMln"))
            shares = mln * 1e6 if mln == mln else float("nan")
        if pd.notna(d) and shares == shares:
            pts.append({"share_date": d, "shares_outstanding": shares})
    wide = wide.sort_values("period_end").copy()
    if not pts:
        wide["shares_outstanding"] = float("nan")
        return wide
    shares_df = pd.DataFrame(pts).sort_values("share_date")
    merged = pd.merge_asof(
        wide,
        shares_df,
        left_on="period_end",
        right_on="share_date",
        tolerance=pd.Timedelta(days=SHARES_MATCH_TOLERANCE_DAYS),
        direction="nearest",
    )
    return merged.drop(columns=["share_date"])


def parse_fundamentals(code: str, payload: dict[str, Any]) -> FundamentalsParse:
    """EODHD fundamentals JSON -> master row + wide statement table.

    ``report_date`` is the latest ``filing_date`` across the three statements
    of a period. Rows from the 'quarterly' collection take their
    ``period_months`` from the cadence inferred from period-end spacing.
    """
    symbol = normalise_symbol(code)
    master = _master_row(symbol, payload.get("General") or {})
    financials = payload.get("Financials") or {}
    earnings = payload.get("Earnings") or {}

    q_ends = [
        to_timestamp(e.get("date"))
        for name, _ in STATEMENTS
        for e in _entries((financials.get(name) or {}).get("quarterly"))
    ]
    cadence = infer_period_months(q_ends)

    frames = []
    for collection, months in (("quarterly", cadence), ("yearly", 12)):
        wide = _statement_rows(financials, collection, months)
        if wide.empty:
            continue
        wide = _attach_eps(wide, earnings, collection)
        wide = _attach_shares(wide, payload, collection)
        frames.append(wide)

    if not frames:
        return FundamentalsParse(master, pd.DataFrame(columns=WIDE_COLUMNS), cadence)
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = symbol
    for col in WIDE_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan") if col in ALL_ITEMS else None
    return FundamentalsParse(master, out[WIDE_COLUMNS], cadence)
