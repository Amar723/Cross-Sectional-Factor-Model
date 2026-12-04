"""Ingestion orchestration: vendor -> canonical tables -> the repo's stores.

Both entry points (EODHD API, vendor CSV exports) end in the same writers, so
everything downstream is source-agnostic. Writes are idempotent per symbol.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...config import Settings
from ...logging_setup import get_logger
from ..store import ensure_dirs
from .eodhd import (
    EodhdClient,
    EodhdNotFoundError,
    parse_eod,
    parse_fundamentals,
    parse_symbol_list,
)
from .files import load_fundamentals_csv, load_master_csv, load_prices_csv
from .fundamentals import normalise_fundamentals, replace_symbol_partitions, write_fundamentals
from .schema import MASTER_COLUMNS, WIDE_COLUMNS, normalise_symbol
from .universe import _excluded_types, load_security_master

log = get_logger(__name__)

STALE_DAYS = 30
BATCH = 50


# ---------------------------------------------------------------------------
# security master
# ---------------------------------------------------------------------------


def _blank_master() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in MASTER_COLUMNS})


def merge_master(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Overlay ``new`` on ``old`` by symbol; a null in ``new`` never erases a value in ``old``."""
    if old.empty:
        out = new.copy()
    elif new.empty:
        out = old.copy()
    else:
        out = (
            new.drop_duplicates("symbol", keep="last")
            .set_index("symbol")
            .combine_first(old.drop_duplicates("symbol", keep="last").set_index("symbol"))
            .reset_index()
        )
    for c in MASTER_COLUMNS:
        if c not in out.columns:
            out[c] = None
    return out[MASTER_COLUMNS].sort_values("symbol").reset_index(drop=True)


def save_master(s: Settings, master: pd.DataFrame) -> Path:
    path = Path(s.data.security_master_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(path, index=False)
    return path


def upsert_master(s: Settings, new: pd.DataFrame) -> pd.DataFrame:
    merged = merge_master(load_security_master(s), new)
    save_master(s, merged)
    return merged


def refresh_price_spans(s: Settings, prices: pd.DataFrame) -> pd.DataFrame:
    """Fill first/last price date and a delisting date from the price history itself.

    EODHD documents no delisting date, and a vendor's flag can be stale, so a
    name that stops trading more than ``STALE_DAYS`` before the data ends is
    treated as delisted on its last trading day.
    """
    if prices.empty:
        return load_security_master(s)
    span = prices.groupby("symbol")["date"].agg(first_price_date="min", last_price_date="max")
    end = prices["date"].max()
    gone = span["last_price_date"] < end - pd.Timedelta(days=STALE_DAYS)
    span["is_delisted"] = gone
    span["delisting_date"] = span["last_price_date"].where(gone)
    new = span.reset_index()
    for c in MASTER_COLUMNS:
        if c not in new.columns:
            new[c] = None
    master = load_security_master(s)
    if not master.empty:
        # keep vendor facts (name, sector ...) and refresh only the span columns
        span_cols = [
            "symbol",
            "first_price_date",
            "last_price_date",
            "delisting_date",
            "is_delisted",
        ]
        keep = master.drop(columns=span_cols[1:], errors="ignore")
        # symbols outside this run keep their earlier spans (a --limit or resumed run)
        others = master.loc[~master["symbol"].isin(new["symbol"]), span_cols]
        merged = keep.merge(
            pd.concat([new[span_cols], others], ignore_index=True), on="symbol", how="outer"
        )
        for c in MASTER_COLUMNS:
            if c not in merged.columns:
                merged[c] = None
        merged["sector"] = merged["sector"].fillna("Unknown")
        merged["industry"] = merged["industry"].fillna("")
        out = merged[MASTER_COLUMNS].sort_values("symbol").reset_index(drop=True)
    else:
        new["sector"] = "Unknown"
        new["industry"] = ""
        out = new[MASTER_COLUMNS].sort_values("symbol").reset_index(drop=True)
    save_master(s, out)
    return out


# ---------------------------------------------------------------------------
# EODHD
# ---------------------------------------------------------------------------


def ingest_master_eodhd(s: Settings, client: EodhdClient | None = None) -> int:
    """Active + delisted symbol lists -> security master (names, types, ISINs)."""
    ensure_dirs(s)
    client = client or EodhdClient(s)
    active = parse_symbol_list(client.symbol_list(delisted=False), delisted=False)
    gone = parse_symbol_list(client.symbol_list(delisted=True), delisted=True)
    both = set(active["symbol"]) & set(gone["symbol"])
    if both:
        log.warning(
            "%d codes appear in both the active and delisted lists (reused codes?); keeping the "
            "active one. First few: %s",
            len(both),
            sorted(both)[:10],
        )
    listed = pd.concat([gone[~gone["symbol"].isin(both)], active], ignore_index=True)
    listed["sector"] = None
    listed["industry"] = None
    master = upsert_master(s, listed)
    log.info("Security master: %d symbols (%d delisted)", len(master), len(gone))
    return len(master)


def _tradeable_symbols(s: Settings, limit: int | None) -> list[str]:
    master = load_security_master(s)
    if master.empty:
        raise RuntimeError("No security master -- run `csfm ingest asx-master` first.")
    keep = master[~_excluded_types(master, s.universe.pit).to_numpy()]
    symbols = sorted(keep["symbol"].astype(str).unique())
    return symbols[:limit] if limit else symbols


def ingest_prices_eodhd(
    s: Settings,
    limit: int | None = None,
    start: str | None = None,
    end: str | None = None,
    client: EodhdClient | None = None,
) -> int:
    ensure_dirs(s)
    client = client or EodhdClient(s)
    start = start or s.universe.start_date
    end = end or s.universe.end_date
    symbols = _tradeable_symbols(s, limit)
    log.info("EODHD prices: %d symbols, %s -> %s", len(symbols), start, end)
    persisted = 0
    spans: list[pd.DataFrame] = []
    batch: list[pd.DataFrame] = []
    for n, sym in enumerate(symbols, 1):
        try:
            bars = parse_eod(sym, client.eod(sym, start, end))
        except EodhdNotFoundError:
            log.debug("no EOD data for %s", sym)
            continue
        if bars.empty:
            continue
        batch.append(bars)
        if len(batch) >= BATCH or n == len(symbols):
            persisted += _flush_prices(s, batch, spans)
            batch = []
            log.info("  %d / %d symbols", n, len(symbols))
    if batch:
        persisted += _flush_prices(s, batch, spans)
    if spans:
        refresh_price_spans(s, pd.concat(spans, ignore_index=True))
    # the index is stored under benchmark_symbol but kept out of spans, so it never joins the master
    try:
        rows = client.eod(s.eodhd.benchmark_code, start, end)
    except EodhdNotFoundError:
        rows = []
    bench = parse_eod(s.universe.benchmark_symbol, rows)
    if bench.empty:
        log.warning("No benchmark rows for %s (the audit will fail)", s.eodhd.benchmark_code)
    else:
        _flush_prices(s, [bench], [])
    return persisted


def _flush_prices(s: Settings, batch: list[pd.DataFrame], spans: list[pd.DataFrame]) -> int:
    prices = pd.concat(batch, ignore_index=True)
    prices["year"] = prices["date"].dt.year
    replace_symbol_partitions(prices, Path(s.data.prices_dir), ["symbol", "year"])
    spans.append(prices[["symbol", "date"]])
    return prices["symbol"].nunique()


def ingest_fundamentals_eodhd(
    s: Settings, limit: int | None = None, client: EodhdClient | None = None
) -> dict[str, int]:
    ensure_dirs(s)
    client = client or EodhdClient(s)
    symbols = _tradeable_symbols(s, limit)
    wides, masters, cadences = [], [], {}
    for n, sym in enumerate(symbols, 1):
        try:
            parsed = parse_fundamentals(sym, client.fundamentals(sym))
        except EodhdNotFoundError:
            continue
        masters.append(pd.DataFrame([parsed.master]))
        if not parsed.wide.empty:
            wides.append(parsed.wide)
            cadences[sym] = parsed.cadence_months
        if n % 100 == 0:
            log.info("  fundamentals %d / %d", n, len(symbols))
    return _finish_fundamentals(s, wides, masters, cadences)


def _finish_fundamentals(
    s: Settings,
    wides: list[pd.DataFrame],
    masters: list[pd.DataFrame],
    cadences: dict[str, int],
) -> dict[str, int]:
    if masters:
        upsert_master(s, pd.concat(masters, ignore_index=True))
    if not wides:
        log.warning("No fundamentals parsed.")
        return {}
    wide = pd.concat(wides, ignore_index=True)[WIDE_COLUMNS]
    datasets, stats = normalise_fundamentals(wide, s)
    write_fundamentals(s, datasets)
    if cadences:
        mix = pd.Series(cadences).value_counts().to_dict()
        log.info("Vendor 'quarterly' cadence inferred per symbol (months -> symbols): %s", mix)
    return stats


# ---------------------------------------------------------------------------
# vendor files (Norgate / SIRCA / DatAnalysis exports, or any CSV)
# ---------------------------------------------------------------------------


def ingest_prices_files(
    s: Settings, path: str | Path, column_map: dict[str, str] | None = None
) -> int:
    ensure_dirs(s)
    prices = load_prices_csv(path, column_map)
    if prices.empty:
        log.warning("No price rows read from %s", path)
        return 0
    batch = [prices[prices["symbol"] == sym] for sym in prices["symbol"].unique()]
    spans: list[pd.DataFrame] = []
    persisted = 0
    for i in range(0, len(batch), BATCH):
        persisted += _flush_prices(s, batch[i : i + BATCH], spans)
    refresh_price_spans(s, pd.concat(spans, ignore_index=True))
    return persisted


def ingest_master_files(
    s: Settings, path: str | Path, column_map: dict[str, str] | None = None
) -> int:
    ensure_dirs(s)
    return len(upsert_master(s, load_master_csv(path, column_map)))


def ingest_fundamentals_files(
    s: Settings, path: str | Path, column_map: dict[str, str] | None = None
) -> dict[str, int]:
    ensure_dirs(s)
    wide = load_fundamentals_csv(path, column_map)
    wide["symbol"] = wide["symbol"].map(normalise_symbol)
    return _finish_fundamentals(s, [wide], [], {})
