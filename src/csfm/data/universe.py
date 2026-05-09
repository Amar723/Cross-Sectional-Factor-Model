"""Point-in-time universe construction.

Strategy:

1. Seed with the current S&P 500 from Wikipedia (free, accurate, includes
   GICS sector + ticker + headquarters).
2. Reconstruct historical S&P 500 membership by replaying the
   "List of S&P 500 changes" Wikipedia table backwards from today.
3. Optionally attach delisted tickers from Alpha Vantage ``LISTING_STATUS``
   so we don't lose names that bankrupted between 2010 and today (1 API
   call total).
4. Emit a long-form ``(date, symbol, sector)`` table with one row per
   active membership-day.

Russell 3000 history is not free; for the AV-only path the curated subset
(top 300 by ADV) is the workhorse. The Wikipedia S&P 500 + delisted-bridge
gives ~500-650 unique symbols spanning 2010-today, which is plenty to
demonstrate cross-sectional factor mechanics on free data.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger
from .store import ensure_dirs, write_parquet_partitioned

log = get_logger(__name__)

SP500_CURRENT_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
UNIVERSE_FILE = "universe.parquet"


def _read_wiki_tables(url: str) -> list[pd.DataFrame]:
    """Wrap pandas.read_html with a friendly UA so Wikipedia accepts us."""
    try:
        return pd.read_html(url, storage_options={"User-Agent": "csfm/0.1 (+https://github.com)"})
    except Exception as e:
        log.warning("Wikipedia fetch failed (%s); using cached fallback if available.", e)
        return []


def _fetch_sp500_current() -> pd.DataFrame:
    tables = _read_wiki_tables(SP500_CURRENT_URL)
    if not tables:
        return pd.DataFrame(columns=["symbol", "name", "sector", "industry"])
    cur = tables[0]
    cur = cur.rename(
        columns={
            "Symbol": "symbol",
            "Security": "name",
            "GICS Sector": "sector",
            "GICS Sub-Industry": "industry",
            "Date added": "date_added",
        }
    )
    keep = ["symbol", "name", "sector", "industry"]
    if "date_added" in cur.columns:
        cur["date_added"] = pd.to_datetime(cur["date_added"], errors="coerce")
        keep.append("date_added")
    cur["symbol"] = cur["symbol"].astype(str).str.replace(".", "-", regex=False)
    return cur[keep].drop_duplicates("symbol")


def _fetch_sp500_changes() -> pd.DataFrame:
    """Returns long-form changes table with columns: date, action, symbol."""
    tables = _read_wiki_tables(SP500_CURRENT_URL)
    if len(tables) < 2:
        return pd.DataFrame(columns=["date", "action", "symbol"])
    changes = tables[1].copy()
    # Wikipedia uses a multi-index header: (Added/Removed) by (Ticker/Security).
    if isinstance(changes.columns, pd.MultiIndex):
        changes.columns = [
            "_".join(str(x) for x in c if str(x) != "nan").strip() for c in changes.columns
        ]
    rows: list[dict] = []
    date_col = next((c for c in changes.columns if "date" in c.lower()), None)
    add_col = next(
        (c for c in changes.columns if "added" in c.lower() and "ticker" in c.lower()), None
    )
    rem_col = next(
        (c for c in changes.columns if "removed" in c.lower() and "ticker" in c.lower()), None
    )
    if not date_col:
        return pd.DataFrame(columns=["date", "action", "symbol"])
    changes[date_col] = pd.to_datetime(changes[date_col], errors="coerce")
    for _, r in changes.iterrows():
        d = r.get(date_col)
        if pd.isna(d):
            continue
        if add_col and pd.notna(r.get(add_col)):
            rows.append({"date": d, "action": "add", "symbol": str(r[add_col]).replace(".", "-")})
        if rem_col and pd.notna(r.get(rem_col)):
            rows.append(
                {"date": d, "action": "remove", "symbol": str(r[rem_col]).replace(".", "-")}
            )
    return pd.DataFrame(rows)


def _replay_sp500_membership(
    current: pd.DataFrame,
    changes: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Replay add/remove events backward from today to build PIT membership.

    Returns a frame ``(symbol, start_date, end_date, sector)``.
    """
    today = pd.Timestamp(date.today())
    sectors = dict(zip(current["symbol"], current["sector"], strict=False))
    active: dict[str, pd.Timestamp] = dict.fromkeys(current["symbol"], today)
    intervals: list[dict] = []

    if not changes.empty:
        for _, r in changes.sort_values("date", ascending=False).iterrows():
            d = r["date"]
            sym = r["symbol"]
            if r["action"] == "add":
                # symbol joined at d -> close interval starting at d
                if sym in active:
                    intervals.append({"symbol": sym, "start_date": d, "end_date": active.pop(sym)})
            elif r["action"] == "remove":
                # symbol left at d -> it was active up to d, predecessor period unknown
                active.setdefault(sym, d)

    for sym, end_dt in active.items():
        intervals.append({"symbol": sym, "start_date": start, "end_date": end_dt})

    df = pd.DataFrame(intervals)
    if df.empty:
        df = pd.DataFrame({"symbol": current["symbol"], "start_date": start, "end_date": today})
    df["start_date"] = pd.to_datetime(df["start_date"]).clip(lower=start)
    df["end_date"] = pd.to_datetime(df["end_date"]).clip(upper=end)
    df = df[df["start_date"] <= df["end_date"]]
    df["sector"] = df["symbol"].map(sectors).fillna("Unknown")
    return df.reset_index(drop=True)


def _delisted_bridge(s: Settings, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Use AV LISTING_STATUS (cached, 1 API call) to add delisted bridge rows.

    Falls back gracefully if the API key is missing or rate-limited.
    """
    try:
        from .alpha_vantage_client import fetch_listing_status

        df = fetch_listing_status(s, state="delisted")
    except Exception as e:
        log.info("Skipping delisted bridge (no AV access yet): %s", e)
        return pd.DataFrame(columns=["symbol", "start_date", "end_date", "sector"])
    if df.empty:
        return pd.DataFrame(columns=["symbol", "start_date", "end_date", "sector"])
    df = df[(df.get("assetType") == "Stock") & (df.get("exchange").isin(["NYSE", "NASDAQ"]))]
    out = pd.DataFrame(
        {
            "symbol": df["symbol"].astype(str).str.replace(".", "-", regex=False),
            "start_date": pd.to_datetime(df.get("ipoDate"), errors="coerce")
            .fillna(start)
            .clip(lower=start),
            "end_date": pd.to_datetime(df.get("delistingDate"), errors="coerce")
            .fillna(end)
            .clip(upper=end),
            "sector": "Unknown",
        }
    )
    out = out[out["start_date"] <= out["end_date"]].drop_duplicates("symbol")
    return out.reset_index(drop=True)


def build_universe(s: Settings, refresh: bool = False) -> pd.DataFrame:
    """Build and persist the point-in-time universe.

    Returns a frame ``(symbol, start_date, end_date, sector)`` and writes
    it to ``data/universe.parquet`` for downstream consumers.
    """
    ensure_dirs(s)
    out_path = Path(s.data.root_dir) / UNIVERSE_FILE
    if out_path.exists() and not refresh:
        log.info("Loading cached universe from %s", out_path)
        return pd.read_parquet(out_path)

    start = pd.Timestamp(s.universe.start_date)
    end = pd.Timestamp(s.universe.end_date)
    log.info("Building universe: %s -> %s", start.date(), end.date())

    current = _fetch_sp500_current()
    if current.empty:
        log.warning("Wikipedia returned no S&P 500 rows; the universe will be tiny.")
    changes = _fetch_sp500_changes()
    sp500 = _replay_sp500_membership(current, changes, start, end)
    bridge = _delisted_bridge(s, start, end)

    universe = pd.concat([sp500, bridge], ignore_index=True)
    universe = (
        universe.sort_values(["symbol", "start_date"])
        .drop_duplicates(subset=["symbol", "start_date"], keep="first")
        .reset_index(drop=True)
    )
    universe.to_parquet(out_path, index=False)
    log.info(
        "Wrote universe: %d intervals across %d symbols -> %s",
        len(universe),
        universe["symbol"].nunique(),
        out_path,
    )
    return universe


def universe_symbols(s: Settings) -> list[str]:
    """All unique symbols in the persisted universe."""
    df = build_universe(s, refresh=False)
    return sorted(df["symbol"].astype(str).unique().tolist())


def expand_to_daily(universe: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Expand interval-form universe to a long ``(date, symbol, sector)`` frame.

    ``calendar`` is the trading-day index (typically derived from SPY prices).
    """
    rows: list[pd.DataFrame] = []
    for _, r in universe.iterrows():
        mask = (calendar >= r["start_date"]) & (calendar <= r["end_date"])
        days = calendar[mask]
        if len(days) == 0:
            continue
        rows.append(pd.DataFrame({"date": days, "symbol": r["symbol"], "sector": r["sector"]}))
    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "sector"])
    return (
        pd.concat(rows, ignore_index=True)
        .drop_duplicates(["date", "symbol"])
        .reset_index(drop=True)
    )


def write_universe_parquet(s: Settings, df: pd.DataFrame) -> Path:
    """Persist a daily-expanded universe to ``data/features/universe/`` for SQL views."""
    base = Path(s.data.features_dir) / "universe"
    write_parquet_partitioned(df.assign(year=df["date"].dt.year), base, ["year"])
    return base
