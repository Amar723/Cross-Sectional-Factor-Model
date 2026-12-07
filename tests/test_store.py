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


def test_rewriting_a_partition_replaces_it(tmp_path):
    df = pd.DataFrame({"year": [2024, 2024], "x": [1.0, 2.0]})
    write_parquet_partitioned(df, tmp_path, ["year"])
    write_parquet_partitioned(df.assign(x=[3.0, 4.0]), tmp_path, ["year"])
    assert sorted(read_parquet_dataset(tmp_path)["x"]) == [3.0, 4.0]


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


def test_stray_weekend_and_holiday_rows_are_dropped():
    from csfm.data.store import trading_days_only

    days = pd.bdate_range("2024-01-02", periods=40)
    rows = [{"date": d, "symbol": f"S{i}", "close": 1.0} for d in days for i in range(30)]
    rows.append({"date": pd.Timestamp("2024-01-06"), "symbol": "S0", "close": 1.0})  # a Saturday
    holiday = days[10]
    rows = [r for r in rows if r["date"] != holiday or r["symbol"] == "S0"]  # 1 of 30 traded
    out = trading_days_only(pd.DataFrame(rows))
    kept = set(pd.to_datetime(out["date"]))
    assert pd.Timestamp("2024-01-06") not in kept and holiday not in kept
    assert len(kept) == len(days) - 1
