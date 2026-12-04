"""Coverage universe: every ASX common-stock listing with its sector and listed dates.

Who is *investable* on a given date is the point-in-time eligibility table in
:mod:`csfm.data.asx.universe` (``csfm universe build``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger
from .store import ensure_dirs, write_parquet_partitioned

log = get_logger(__name__)

UNIVERSE_FILE = "universe.parquet"


def _build_universe_asx(s: Settings) -> pd.DataFrame:
    """Coverage universe for the ASX: every common-stock listing in the security master.

    This is *which symbols to download and which sector each has*, not who is
    investable on a given date; the latter is the point-in-time eligibility
    table from ``csfm universe build`` (``csfm.data.asx.universe``).
    """
    from .asx.universe import _excluded_types, load_security_master

    master = load_security_master(s)
    if master.empty:
        raise RuntimeError(
            "No security master -- run `csfm ingest asx-master` (or import one with "
            "`csfm ingest asx-files --master ...`)."
        )
    master = master[~_excluded_types(master, s.universe.pit).to_numpy()]
    start = pd.Timestamp(s.universe.start_date)
    end = pd.Timestamp(s.universe.end_date)
    first = pd.to_datetime(master["first_price_date"]).fillna(
        pd.to_datetime(master["listing_date"])
    )
    out = pd.DataFrame(
        {
            "symbol": master["symbol"].astype(str).to_numpy(),
            "start_date": np.maximum(first.fillna(start).to_numpy(), np.datetime64(start)),
            "end_date": np.minimum(
                pd.to_datetime(master["delisting_date"]).fillna(end).to_numpy(), np.datetime64(end)
            ),
            "sector": master["sector"].fillna("Unknown").to_numpy(),
        }
    )
    out = out[out["start_date"] <= out["end_date"]].drop_duplicates("symbol").reset_index(drop=True)
    out.to_parquet(Path(s.data.root_dir) / UNIVERSE_FILE, index=False)
    return out


def build_universe(s: Settings, refresh: bool = False) -> pd.DataFrame:
    """Coverage universe ``(symbol, start_date, end_date, sector)`` from the security master.

    Always rebuilt (it is cheap); ``refresh`` is kept for callers. Written to
    ``data/universe.parquet``.
    """
    ensure_dirs(s)
    return _build_universe_asx(s)


def universe_symbols(s: Settings) -> list[str]:
    """All unique symbols in the persisted universe."""
    coverage = build_universe(s, refresh=False)
    return sorted(coverage["symbol"].astype(str).unique().tolist())


def expand_to_daily(universe: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Expand interval-form universe to a long ``(date, symbol, sector)`` frame.

    ``calendar`` is the trading-day index.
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
