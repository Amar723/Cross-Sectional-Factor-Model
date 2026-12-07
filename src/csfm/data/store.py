"""Parquet + DuckDB store.

Hive-partitioned parquet for prices/fundamentals; a single
DuckDB connection exposed for cross-sectional SQL queries. All paths come
from :class:`csfm.config.Settings`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import Settings
from ..logging_setup import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# directories
# ---------------------------------------------------------------------------


def ensure_dirs(s: Settings) -> None:
    """Create the data directory tree if missing."""
    for p in (
        s.data.root_dir,
        s.data.cache_dir,
        s.data.prices_dir,
        s.data.fundamentals_dir,
        s.data.features_dir,
    ):
        Path(p).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# parquet helpers
# ---------------------------------------------------------------------------


def write_parquet_partitioned(
    df: pd.DataFrame,
    base_dir: str | Path,
    partition_cols: list[str],
) -> int:
    """Write ``df`` as Hive-partitioned parquet under ``base_dir``.

    Returns the number of files written.
    """
    if df.empty:
        return 0
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_to_dataset(
        table,
        root_path=str(base),
        partition_cols=partition_cols,
        existing_data_behavior="delete_matching",  # a rewrite replaces, never doubles
        compression="zstd",
    )
    return df.groupby(partition_cols).ngroups


def read_parquet_dataset(
    base_dir: str | Path,
    columns: list[str] | None = None,
    filters: list[tuple[str, str, object]] | None = None,
) -> pd.DataFrame:
    """Read a Hive-partitioned parquet directory back into a DataFrame."""
    base = Path(base_dir)
    if not base.exists() or not any(base.rglob("*.parquet")):
        return pd.DataFrame()
    table = pq.read_table(
        str(base),
        columns=columns,
        filters=filters,
    )
    return table.to_pandas()


# ---------------------------------------------------------------------------
# DuckDB
# ---------------------------------------------------------------------------


@contextmanager
def duckdb_conn(s: Settings, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a DuckDB connection backed by ``s.data.duckdb_path``.

    Registers convenience views over the parquet directories.
    """
    ensure_dirs(s)
    con = duckdb.connect(s.data.duckdb_path, read_only=read_only)
    try:
        _register_parquet_views(con, s)
        yield con
    finally:
        con.close()


def _register_parquet_views(con: duckdb.DuckDBPyConnection, s: Settings) -> None:
    """Create or replace views over the on-disk parquet datasets."""
    mapping = {
        "v_prices": s.data.prices_dir,
        "v_fundamentals": s.data.fundamentals_dir,
        "v_features": s.data.features_dir,
    }
    for view, path in mapping.items():
        glob = f"{path}/**/*.parquet"
        try:
            con.execute(
                f"""
                CREATE OR REPLACE VIEW {view} AS
                SELECT * FROM read_parquet('{glob}', hive_partitioning=true)
                """
            )
        except duckdb.Error:
            # No files yet -> drop any stale view, leave it absent.
            con.execute(f"DROP VIEW IF EXISTS {view}")


def query(s: Settings, sql: str) -> pd.DataFrame:
    """One-shot read-only DuckDB query."""
    with duckdb_conn(s, read_only=False) as con:
        return con.execute(sql).df()


def load_prices(
    s: Settings,
    symbols: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Read OHLCV back from the parquet store."""
    filters: list[tuple[str, str, object]] = []
    if symbols:
        filters.append(("symbol", "in", list(symbols)))
    prices = read_parquet_dataset(s.data.prices_dir, filters=filters or None)
    if prices.empty:
        return prices
    if start:
        prices = prices[prices["date"] >= pd.Timestamp(start)]
    if end:
        prices = prices[prices["date"] <= pd.Timestamp(end)]
    prices = trading_days_only(prices)
    prices = prices.sort_values(["symbol", "date"]).reset_index(drop=True)
    if "adj_close" not in prices.columns:
        prices["adj_close"] = prices["close"]
    return prices


THIN_DAY_FRACTION = 1 / 3


def trading_days_only(prices: pd.DataFrame) -> pd.DataFrame:
    """Drop rows dated on days the market was shut.

    EODHD carries stray rows on weekends and public holidays (1 January 2024 has a price
    for one company). Treated as trading days, they shorten every rolling window and left
    whole months with no eligible stock. A day counts if it is a weekday on which at least
    ``THIN_DAY_FRACTION`` of the usual number of symbols (rolling 21-day median) has a price.
    """
    dates = pd.to_datetime(prices["date"])
    weekday = (dates.dt.day_of_week < 5).to_numpy()
    counts = prices.loc[weekday].groupby(dates[weekday])["symbol"].nunique().sort_index()
    usual = counts.rolling(21, center=True, min_periods=5).median()
    good = counts.index[(counts >= THIN_DAY_FRACTION * usual).to_numpy()]
    return prices[weekday & dates.isin(good).to_numpy()]
