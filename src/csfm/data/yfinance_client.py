"""yfinance bulk OHLCV downloader.

Free, fast, batched. We always include the benchmark symbol (SPY) so the
beta and idiosyncratic-vol factors have something to regress against.

Output schema (per row): ``date, symbol, open, high, low, close, adj_close,
volume, dividends, splits``. Stored Hive-partitioned by ``symbol`` under
``data.prices_dir``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import yfinance as yf

from ..config import Settings
from ..logging_setup import get_logger
from .store import ensure_dirs, write_parquet_partitioned
from .universe import universe_symbols

log = get_logger(__name__)


def _normalise_panel(panel: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Reshape yfinance's wide multi-index frame into long format."""
    if panel is None or panel.empty:
        return pd.DataFrame()
    if isinstance(panel.columns, pd.MultiIndex):
        # panel columns: (field, symbol). Stack symbols -> long.
        panel = panel.stack(level=1, future_stack=True)  # noqa: PD013
        panel.index.names = ["date", "symbol"]
        df = panel.reset_index()
    else:
        # single-symbol case
        sym = symbols[0]
        df = panel.reset_index().assign(symbol=sym)
    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
            "Dividends": "dividends",
            "Stock Splits": "splits",
        }
    )
    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["close"])
    df["symbol"] = df["symbol"].astype(str)
    df = df[df["volume"].fillna(0) >= 0]
    return (
        df[
            [
                "date",
                "symbol",
                "open",
                "high",
                "low",
                "close",
                "adj_close",
                "volume",
            ]
        ]
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )


def _chunked(it: Iterable[str], size: int) -> Iterable[list[str]]:
    chunk: list[str] = []
    for x in it:
        chunk.append(x)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def download_prices(
    s: Settings,
    start: str | None = None,
    end: str | None = None,
    limit: int | None = None,
) -> int:
    """Bulk-download OHLCV for the universe (plus SPY) from yfinance.

    Writes Hive-partitioned parquet under ``data.prices_dir``. Returns the
    number of unique tickers persisted.
    """
    ensure_dirs(s)
    syms = universe_symbols(s)
    if not syms:
        raise RuntimeError("Universe is empty -- run `csfm ingest universe` first.")
    syms = sorted({*(syms[:limit] if limit else syms), s.universe.benchmark_symbol})
    s_start = start or s.universe.start_date
    s_end = end or s.universe.end_date
    log.info("yfinance: downloading %d tickers, %s -> %s", len(syms), s_start, s_end)

    out_dir = Path(s.data.prices_dir)
    persisted = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for chunk in _chunked(syms, s.yfinance.batch_size):
            try:
                panel = yf.download(
                    tickers=" ".join(chunk),
                    start=s_start,
                    end=s_end,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    threads=s.yfinance.threads,
                    group_by="column",
                )
            except Exception as e:
                log.warning("yfinance chunk failed (%s); retrying single-threaded.", e)
                panel = yf.download(
                    tickers=" ".join(chunk),
                    start=s_start,
                    end=s_end,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                    group_by="column",
                )
            df = _normalise_panel(panel, chunk)
            if df.empty:
                continue
            df["year"] = df["date"].dt.year
            write_parquet_partitioned(df, out_dir, partition_cols=["symbol", "year"])
            persisted += df["symbol"].nunique()
            log.info("  chunk done: %d tickers, %d rows", df["symbol"].nunique(), len(df))
    return persisted


def load_prices(
    s: Settings,
    symbols: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Read OHLCV back from the parquet store."""
    from .store import read_parquet_dataset

    filters: list[tuple[str, str, object]] = []
    if symbols:
        filters.append(("symbol", "in", list(symbols)))
    df = read_parquet_dataset(s.data.prices_dir, filters=filters or None)
    if df.empty:
        return df
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    return df
