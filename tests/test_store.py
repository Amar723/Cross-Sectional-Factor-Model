"""Parquet + DuckDB store tests."""

from __future__ import annotations

import pandas as pd

from csfm.data.store import (
    duckdb_conn,
    ensure_dirs,
    read_parquet_dataset,
    write_parquet_partitioned,
)


def test_write_and_read_partitioned(tmp_settings, fake_prices):
    ensure_dirs(tmp_settings)
    fake_prices = fake_prices.copy()
    fake_prices["year"] = fake_prices["date"].dt.year
    n = write_parquet_partitioned(
        fake_prices, tmp_settings.data.prices_dir, partition_cols=["symbol", "year"]
    )
    assert n == fake_prices[["symbol", "year"]].drop_duplicates().shape[0]

    df = read_parquet_dataset(tmp_settings.data.prices_dir)
    assert not df.empty
    assert set(df["symbol"].unique()) == {"AAA", "BBB", "SPY"}
    assert (df["close"] > 0).all()


def test_rewrite_replaces_partition_not_duplicates(tmp_settings, fake_prices):
    ensure_dirs(tmp_settings)
    df = fake_prices.assign(year=fake_prices["date"].dt.year)
    for _ in range(2):
        write_parquet_partitioned(df, tmp_settings.data.prices_dir, ["symbol", "year"])
    assert len(read_parquet_dataset(tmp_settings.data.prices_dir)) == len(df)


def test_duckdb_view_over_prices(tmp_settings, fake_prices):
    ensure_dirs(tmp_settings)
    fake_prices = fake_prices.copy()
    fake_prices["year"] = fake_prices["date"].dt.year
    write_parquet_partitioned(
        fake_prices, tmp_settings.data.prices_dir, partition_cols=["symbol", "year"]
    )
    with duckdb_conn(tmp_settings) as con:
        out = con.execute(
            "SELECT symbol, COUNT(*) AS n FROM v_prices GROUP BY symbol ORDER BY symbol"
        ).df()
    assert list(out["symbol"]) == ["AAA", "BBB", "SPY"]
    assert (out["n"] > 200).all()


def test_duckdb_handles_empty_data(tmp_settings):
    ensure_dirs(tmp_settings)
    # No parquet files yet -> connection should still open cleanly.
    with duckdb_conn(tmp_settings) as con:
        result = con.execute("SELECT 1 AS x").df()
    assert isinstance(result, pd.DataFrame)
    assert result.iloc[0, 0] == 1
