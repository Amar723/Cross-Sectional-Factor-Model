"""Parquet + DuckDB store.

Hive-partitioned parquet for prices/fundamentals/news/insider; a single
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
        s.data.news_dir,
        s.data.insider_dir,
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
        # Each write gets a fresh uuid filename, so anything but delete_matching duplicates rows on rerun.
        existing_data_behavior="delete_matching",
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
        "v_news": s.data.news_dir,
        "v_insider": s.data.insider_dir,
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
