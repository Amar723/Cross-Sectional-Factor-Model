"""QSM-2 acceptance checks: is the ingested ASX data actually usable?

These run against whatever is in the store, so they are the test that a vendor
delivers what it advertises. Each check returns a :class:`Check`; ``fail`` means
the model cannot be trusted on this data, ``warn`` means look before you trust.

* history      at least ``min_years`` of daily prices
* benchmark    the benchmark series exists in the price store
* survivorship a meaningful share of symbols stop trading before the data ends
               (a current-constituents-only download has none)
* delistings   at least ``delisting_spot_check_min`` of the named delisted
               companies are present and stop trading
* ticker reuse long gaps inside one symbol, usually a reused ASX code
* market cap   no one-day jumps of more than e-fold (unit or split mismatches)
* reporting    fundamentals carry report dates, with a plausible lag
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from ...config import Settings
from ...logging_setup import get_logger
from ..store import read_parquet_dataset

log = get_logger(__name__)

STALE_DAYS = 30  # no price for this long before the data ends = delisted
MIN_SURVIVORSHIP_SHARE = 0.05
REUSE_GAP_DAYS = 180
MCAP_JUMP_LOG = 1.0
MCAP_JUMP_WARN_SHARE = 0.01  # of all symbol-days
MCAP_JUMP_WARN_SYMBOL_SHARE = 0.02  # of symbols with at least one jump
MIN_REPORT_DATE_COVERAGE = 0.90
MAX_PLAUSIBLE_LAG_DAYS = 270


@dataclass
class Check:
    name: str
    status: str  # "pass" | "warn" | "fail"
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


def history_check(prices: pd.DataFrame, min_years: float = 10.0) -> Check:
    if prices.empty:
        return Check("history", "fail", "price store is empty")
    first, last = prices["date"].min(), prices["date"].max()
    years = (last - first).days / 365.25
    per_year = prices.groupby(prices["date"].dt.year)["symbol"].nunique()
    status = "pass" if years >= min_years else "fail"
    return Check(
        "history",
        status,
        f"{first.date()} -> {last.date()} = {years:.1f} years (need {min_years:g})",
        {
            "first": str(first)[:10],
            "last": str(last)[:10],
            "years": round(years, 2),
            "symbols_per_year": {int(cast(int, k)): int(v) for k, v in per_year.items()},
        },
    )


def benchmark_check(prices: pd.DataFrame, benchmark: str) -> Check:
    rows = int((prices["symbol"] == benchmark).sum()) if not prices.empty else 0
    if rows:
        return Check("benchmark", "pass", f"{benchmark}: {rows} daily rows", {"rows": rows})
    return Check(
        "benchmark",
        "fail",
        f"{benchmark} is not in the price store; beta factors and reports need it. "
        "Import the index series from your vendor.",
    )


def _last_dates(prices: pd.DataFrame) -> pd.DataFrame:
    return cast(pd.DataFrame, prices.groupby("symbol")["date"].agg(first="min", last="max"))


def survivorship_check(prices: pd.DataFrame, stale_days: int = STALE_DAYS) -> Check:
    if prices.empty:
        return Check("survivorship", "fail", "price store is empty")
    span = _last_dates(prices)
    end = prices["date"].max()
    gone = span["last"] < end - pd.Timedelta(days=stale_days)
    share = float(gone.mean())
    status = "pass" if share >= MIN_SURVIVORSHIP_SHARE else "fail"
    return Check(
        "survivorship",
        status,
        f"{int(gone.sum())} of {len(span)} symbols ({share:.0%}) stop trading before {end.date()}; "
        f"a survivorship-free source should show at least {MIN_SURVIVORSHIP_SHARE:.0%}",
        {"delisted": int(gone.sum()), "symbols": len(span), "share": round(share, 4)},
    )


def delisting_spot_check(
    prices: pd.DataFrame, codes: list[str], min_found: int, stale_days: int = STALE_DAYS
) -> Check:
    if prices.empty:
        return Check("delistings", "fail", "price store is empty")
    span = _last_dates(prices)
    end = prices["date"].max()
    rows = []
    for code in codes:
        if code in span.index:
            first, last = span.loc[code, "first"], span.loc[code, "last"]
            delisted = bool(last < end - pd.Timedelta(days=stale_days))
            rows.append(
                {
                    "code": code,
                    "found": True,
                    "first": str(first)[:10],
                    "last": str(last)[:10],
                    "stops_trading": delisted,
                }
            )
        else:
            rows.append(
                {"code": code, "found": False, "first": None, "last": None, "stops_trading": False}
            )
    ok_count = sum(1 for r in rows if r["found"] and r["stops_trading"])
    status = "pass" if ok_count >= min_found else "fail"
    shown = ", ".join(
        f"{r['code']} (last {r['last']})"
        if r["found"] and r["stops_trading"]
        else f"{r['code']} ({'still trading' if r['found'] else 'missing'})"
        for r in rows
    )
    return Check(
        "delistings",
        status,
        f"{ok_count} of {len(codes)} named delistings present and ended (need {min_found}): {shown}. "
        "Confirm each code is the company you expect: ASX reuses codes.",
        {"rows": rows},
    )


def ticker_reuse_check(prices: pd.DataFrame, gap_days: int = REUSE_GAP_DAYS) -> Check:
    if prices.empty:
        return Check("ticker_reuse", "warn", "price store is empty")
    d = prices.sort_values(["symbol", "date"])
    gap = d.groupby("symbol")["date"].diff().dt.days
    big = d.loc[gap >= gap_days, ["symbol", "date"]].assign(gap_days=gap[gap >= gap_days])
    if big.empty:
        return Check("ticker_reuse", "pass", f"no symbol has a gap of {gap_days}+ days")
    names = sorted(big["symbol"].unique())
    return Check(
        "ticker_reuse",
        "warn",
        f"{len(names)} symbols have a {gap_days}+ day gap (possible reused codes or long "
        f"suspensions): {', '.join(names[:15])}{' ...' if len(names) > 15 else ''}",
        {"symbols": names},
    )


def mcap_continuity_check(mcap_long: pd.DataFrame) -> Check:
    """One-day market-cap moves above e-fold usually mean units or split-basis mismatches."""
    m = mcap_long.dropna(subset=["mcap"])
    m = m[m["mcap"] > 0].sort_values(["symbol", "date"])
    if m.empty:
        return Check("market_cap", "warn", "no market caps (no share counts ingested?)")
    step = np.log(m["mcap"]).groupby(m["symbol"]).diff().abs()
    jumps = m.loc[step > MCAP_JUMP_LOG, "symbol"]
    share = len(jumps) / len(m)
    # Judged by symbols as well as rows: a unit mismatch hits a few names for one day
    # each, which is invisible as a share of millions of symbol-days.
    affected = jumps.nunique()
    symbol_share = affected / m["symbol"].nunique()
    bad = share > MCAP_JUMP_WARN_SHARE or symbol_share > MCAP_JUMP_WARN_SYMBOL_SHARE
    worst = jumps.value_counts().head(10)
    return Check(
        "market_cap",
        "warn" if bad else "pass",
        f"{len(jumps)} one-day market-cap moves above e-fold in {len(m)} rows ({share:.2%}), "
        f"{affected} symbols ({symbol_share:.1%}); most affected: {', '.join(worst.index)}"
        if len(jumps)
        else "no one-day market-cap jumps",
        {
            "jumps": len(jumps),
            "rows": len(m),
            "symbols_affected": int(affected),
            "worst": worst.to_dict(),
        },
    )


def reporting_check(income: pd.DataFrame, prices_symbols: set[str]) -> Check:
    if income.empty:
        return Check("reporting", "fail", "no income-statement rows ingested")
    if "reportedDate" in income:
        rd = pd.to_datetime(income["reportedDate"])
    else:
        rd = pd.Series(pd.NaT, index=income.index, dtype="datetime64[ns]")
    coverage = float(rd.notna().mean())
    lag = (rd - pd.to_datetime(income["fiscalDateEnding"])).dt.days.dropna()
    cadence = income["frequency"].value_counts().to_dict()
    covered = set(income["symbol"].astype(str))
    detail = (
        f"report-date coverage {coverage:.0%} (need {MIN_REPORT_DATE_COVERAGE:.0%}); "
        f"median lag {lag.median():.0f} days, {(lag > MAX_PLAUSIBLE_LAG_DAYS).sum()} rows above "
        f"{MAX_PLAUSIBLE_LAG_DAYS}; cadence {cadence}; fundamentals for {len(covered)} of "
        f"{len(prices_symbols)} price symbols"
        if len(lag)
        else f"report-date coverage {coverage:.0%}; no usable lags; cadence {cadence}"
    )
    status = "pass" if coverage >= MIN_REPORT_DATE_COVERAGE else "fail"
    return Check(
        "reporting",
        status,
        detail,
        {
            "coverage": round(coverage, 4),
            "median_lag_days": float(lag.median()) if len(lag) else None,
            "cadence": {str(k): int(v) for k, v in cadence.items()},
        },
    )


def run_audit(s: Settings) -> list[Check]:
    from ..store import load_prices
    from .universe import load_security_master, pit_market_cap

    prices = load_prices(s)
    if not prices.empty:
        prices["symbol"] = prices["symbol"].astype(str)
    base = Path(s.data.fundamentals_dir)
    income = read_parquet_dataset(base / "income")
    shares = read_parquet_dataset(base / "shares")
    master = load_security_master(s)

    checks = [
        history_check(prices),
        benchmark_check(prices, s.universe.benchmark_symbol),
        survivorship_check(prices),
        delisting_spot_check(
            prices, s.universe.delisting_spot_check, s.universe.delisting_spot_check_min
        ),
        ticker_reuse_check(prices),
    ]
    if not prices.empty and not shares.empty:
        checks.append(mcap_continuity_check(pit_market_cap(prices, shares, s)))
    else:
        checks.append(Check("market_cap", "warn", "needs prices and share counts"))
    checks.append(reporting_check(income, set(prices["symbol"]) if not prices.empty else set()))
    if master.empty:
        checks.append(Check("security_master", "fail", "no security master ingested"))
    else:
        checks.append(Check("security_master", "pass", f"{len(master)} symbols"))
    return checks


def write_report(s: Settings, checks: list[Check]) -> Path:
    path = Path(s.data.audit_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in checks], indent=2, default=str))
    return path
