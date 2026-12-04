"""QSM-2: the vendor-file path (Norgate / SIRCA / DatAnalysis exports, or any CSV)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from csfm.data.asx.files import (
    load_fundamentals_csv,
    load_master_csv,
    load_prices_csv,
    parse_column_map,
)
from csfm.data.asx.ingest import (
    ingest_fundamentals_files,
    ingest_master_files,
    ingest_prices_files,
    merge_master,
)
from csfm.data.asx.schema import ALL_ITEMS, MASTER_COLUMNS, PRICE_COLUMNS
from csfm.data.asx.universe import load_security_master
from csfm.data.store import load_prices, read_parquet_dataset

VENDOR_MAP = {"Unadjusted Close": "close", "Close": "adj_close"}


def write_vendor_prices(path: Path, days: pd.DatetimeIndex, raw: float, adj: float) -> Path:
    pd.DataFrame(
        {
            "Date": days.strftime("%Y-%m-%d"),
            "Open": raw,
            "High": raw,
            "Low": raw,
            "Unadjusted Close": raw,
            "Close": adj,
            "Volume": 1000,
        }
    ).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def test_column_map_pairs():
    assert parse_column_map(["Unadjusted Close=close", " Close = adj_close "]) == VENDOR_MAP
    assert parse_column_map(None) == {} and parse_column_map([]) == {}


def test_column_map_without_an_equals_sign_is_rejected():
    with pytest.raises(ValueError, match="Vendor Header=canonical"):
        parse_column_map(["Close"])


def test_vendor_headers_map_to_raw_and_adjusted_close(tmp_path):
    f = write_vendor_prices(
        tmp_path / "BHP.csv", pd.bdate_range("2022-01-03", periods=5), 40.0, 38.0
    )
    df = load_prices_csv(f, VENDOR_MAP)
    assert list(df.columns) == PRICE_COLUMNS
    assert df["symbol"].unique().tolist() == ["BHP"]  # taken from the file name
    assert (df["close"] == 40.0).all() and (df["adj_close"] == 38.0).all()


def test_a_folder_of_per_symbol_files_is_read_and_non_csv_files_are_ignored(tmp_path):
    days = pd.bdate_range("2022-01-03", periods=3)
    write_vendor_prices(tmp_path / "bhp.ax.csv", days, 40.0, 40.0)
    write_vendor_prices(tmp_path / "CBA.csv", days, 100.0, 100.0)
    (tmp_path / "notes.txt").write_text("not data")
    df = load_prices_csv(tmp_path, VENDOR_MAP)
    assert sorted(df["symbol"].unique()) == ["BHP", "CBA"] and len(df) == 6


def test_an_explicit_symbol_column_beats_the_file_name(tmp_path):
    pd.DataFrame(
        {
            "date": ["2022-01-03", "2022-01-03"],
            "symbol": ["aaa.au", "BBB"],
            "close": [1.0, 2.0],
            "volume": [5, 5],
        }
    ).to_csv(tmp_path / "all.csv", index=False)
    assert sorted(load_prices_csv(tmp_path / "all.csv")["symbol"]) == ["AAA", "BBB"]


def test_a_minimal_file_with_only_date_close_and_volume_is_accepted(tmp_path):
    pd.DataFrame(
        {"date": ["2022-01-03", "2022-01-04"], "close": [2.0, 2.1], "volume": [10, 20]}
    ).to_csv(tmp_path / "ABC.csv", index=False)
    df = load_prices_csv(tmp_path / "ABC.csv")
    assert list(df.columns) == PRICE_COLUMNS
    assert df["adj_close"].tolist() == [2.0, 2.1]  # no adjusted series: falls back to close
    assert df["open"].isna().all()


def test_unusable_rows_are_dropped_and_duplicates_collapsed(tmp_path):
    pd.DataFrame(
        {
            "date": ["2022-01-03", "2022-01-03", "2022-01-04", "bad", "2022-01-06"],
            "close": [2.0, 2.5, 0.0, 3.0, -1.0],
            "volume": [10, 10, 10, 10, 10],
        }
    ).to_csv(tmp_path / "ABC.csv", index=False)
    df = load_prices_csv(tmp_path / "ABC.csv")
    assert df["date"].tolist() == [pd.Timestamp("2022-01-03")] and df["close"].iloc[0] == 2.5


def test_empty_folder_gives_an_empty_price_frame(tmp_path):
    df = load_prices_csv(tmp_path)
    assert df.empty and list(df.columns) == PRICE_COLUMNS


def test_master_csv_normalises_codes_and_drops_unknown_columns(tmp_path):
    pd.DataFrame(
        {
            "Code": ["bhp.ax", "CBA", "CBA"],
            "name": ["BHP", "CBA old", "CBA"],
            "sector": ["Materials", None, "Financials"],
            "security_type": ["Common Stock"] * 3,
            "delisting_date": [None, None, "2021-03-31"],
            "colour": ["red", "red", "red"],
        }
    ).to_csv(tmp_path / "m.csv", index=False)
    m = load_master_csv(tmp_path / "m.csv", {"Code": "symbol"})
    assert list(m.columns) == MASTER_COLUMNS
    assert m["symbol"].tolist() == ["BHP", "CBA"]  # duplicate code keeps the last row
    assert m.set_index("symbol").loc["CBA", "sector"] == "Financials"
    assert m.set_index("symbol").loc["CBA", "delisting_date"] == pd.Timestamp("2021-03-31")


def test_master_without_a_symbol_column_is_rejected(tmp_path):
    pd.DataFrame({"name": ["x"]}).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="symbol"):
        load_master_csv(tmp_path / "m.csv")


def test_master_merge_never_erases_a_known_value_with_a_blank():
    old = pd.DataFrame({"symbol": ["AAA"], "name": ["Alpha"], "sector": ["Industrials"]})
    new = pd.DataFrame(
        {"symbol": ["AAA", "BBB"], "name": [None, "Beta"], "sector": ["Materials", None]}
    )
    out = merge_master(old, new).set_index("symbol")
    assert out.loc["AAA", "name"] == "Alpha" and out.loc["AAA", "sector"] == "Materials"
    assert out.loc["BBB", "name"] == "Beta" and list(out.columns) == MASTER_COLUMNS[1:]


# ---------------------------------------------------------------------------
# ingest into the stores
# ---------------------------------------------------------------------------


def two_symbol_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "prices"
    folder.mkdir()
    write_vendor_prices(folder / "LIVE.csv", pd.bdate_range("2022-01-03", "2022-12-30"), 2.0, 2.0)
    write_vendor_prices(folder / "DEAD.csv", pd.bdate_range("2022-01-03", "2022-04-29"), 3.0, 3.0)
    return folder


def test_price_import_writes_the_store_and_marks_the_dead_name_delisted(asx_settings, tmp_path):
    n = ingest_prices_files(asx_settings, two_symbol_folder(tmp_path), VENDOR_MAP)
    assert n == 2
    assert set(load_prices(asx_settings)["symbol"]) == {"LIVE", "DEAD"}
    m = load_security_master(asx_settings).set_index("symbol")
    assert bool(m.loc["DEAD", "is_delisted"]) and pd.Timestamp(
        m.loc["DEAD", "delisting_date"]
    ) == pd.Timestamp("2022-04-29")
    assert not bool(m.loc["LIVE", "is_delisted"]) and pd.isna(m.loc["LIVE", "delisting_date"])
    assert m["sector"].eq("Unknown").all()


def test_price_import_twice_does_not_duplicate_rows(asx_settings, tmp_path):
    folder = two_symbol_folder(tmp_path)
    ingest_prices_files(asx_settings, folder, VENDOR_MAP)
    n = len(load_prices(asx_settings))
    ingest_prices_files(asx_settings, folder, VENDOR_MAP)
    assert len(load_prices(asx_settings)) == n


def test_master_import_then_price_import_keeps_vendor_facts_and_adds_spans(asx_settings, tmp_path):
    pd.DataFrame(
        {
            "symbol": ["LIVE", "DEAD"],
            "name": ["Live Ltd", "Dead Ltd"],
            "sector": ["Materials", "Energy"],
            "security_type": "Common Stock",
        }
    ).to_csv(tmp_path / "m.csv", index=False)
    ingest_master_files(asx_settings, tmp_path / "m.csv")
    ingest_prices_files(asx_settings, two_symbol_folder(tmp_path), VENDOR_MAP)
    m = load_security_master(asx_settings).set_index("symbol")
    assert m.loc["DEAD", "sector"] == "Energy" and m.loc["LIVE", "name"] == "Live Ltd"
    assert pd.Timestamp(m.loc["LIVE", "first_price_date"]) == pd.Timestamp("2022-01-03")


def wide_csv(path: Path, *, currency: str = "AUD", extra_rows: list[dict] | None = None) -> Path:
    base = dict.fromkeys(ALL_ITEMS, np.nan)
    rows = [
        {
            **base,
            "symbol": "AAA.AX",
            "period_end": "2021-12-31",
            "report_date": "2022-02-24",
            "period_months": 6,
            "currency": currency,
            "totalRevenue": 40.0,
            "shares_outstanding": 5e7,
        },
        {
            **base,
            "symbol": "AAA.AX",
            "period_end": "2022-06-30",
            "report_date": "2022-08-26",
            "period_months": 12,
            "currency": currency,
            "totalRevenue": 100.0,
            "shares_outstanding": 5.1e7,
        },
        *(extra_rows or []),
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_fundamentals_import_derives_the_second_half_and_keeps_report_dates(asx_settings, tmp_path):
    stats = ingest_fundamentals_files(asx_settings, wide_csv(tmp_path / "f.csv"))
    assert stats  # the normaliser reports what it kept and dropped
    inc = read_parquet_dataset(Path(asx_settings.data.fundamentals_dir) / "income")
    assert set(inc["symbol"]) == {"AAA"}
    halves = inc[inc["frequency"] == "semiannual"].sort_values("fiscalDateEnding")
    assert halves["totalRevenue"].tolist() == [40.0, 60.0]  # H2 = FY - H1
    assert pd.Timestamp(halves["reportedDate"].iloc[1]) == pd.Timestamp("2022-08-26")


def test_fundamentals_in_another_currency_are_dropped_not_converted(asx_settings, tmp_path):
    f = wide_csv(tmp_path / "f.csv", extra_rows=[])
    df = pd.read_csv(f)
    usd = df.assign(symbol="USD1", currency="USD")
    pd.concat([df, usd]).to_csv(f, index=False)
    ingest_fundamentals_files(asx_settings, f)
    base = Path(asx_settings.data.fundamentals_dir)
    inc = read_parquet_dataset(base / "income")
    usd_rows = inc[inc["symbol"].astype(str) == "USD1"]
    assert usd_rows["totalRevenue"].isna().all()  # money items blanked, never converted
    shares = read_parquet_dataset(base / "shares")
    has_count = shares["symbol"].astype(str).eq("USD1").any()
    assert has_count == df["shares_outstanding"].notna().any()  # the count survives


def test_fundamentals_import_twice_does_not_duplicate_rows(asx_settings, tmp_path):
    f = wide_csv(tmp_path / "f.csv")
    ingest_fundamentals_files(asx_settings, f)
    n = len(read_parquet_dataset(Path(asx_settings.data.fundamentals_dir) / "income"))
    ingest_fundamentals_files(asx_settings, f)
    assert len(read_parquet_dataset(Path(asx_settings.data.fundamentals_dir) / "income")) == n


def test_fundamentals_header_mapping(tmp_path):
    f = wide_csv(tmp_path / "f.csv")
    df = pd.read_csv(f).rename(columns={"report_date": "Announcement Date"})
    df.to_csv(f, index=False)
    out = load_fundamentals_csv(f, {"Announcement Date": "report_date"})
    assert "report_date" in out.columns and out["report_date"].notna().all()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_imports_prices_with_a_header_map(asx_settings, tmp_path, monkeypatch):
    from csfm import cli

    monkeypatch.setattr(cli, "get_settings", lambda: asx_settings)
    folder = two_symbol_folder(tmp_path)
    result = CliRunner().invoke(
        cli.app,
        [
            "ingest",
            "asx-files",
            "--prices",
            str(folder),
            "--map",
            "Unadjusted Close=close",
            "--map",
            "Close=adj_close",
        ],
    )
    assert result.exit_code == 0, result.output
    assert set(load_prices(asx_settings)["symbol"]) == {"LIVE", "DEAD"}


def test_cli_asks_for_something_to_import(asx_settings, monkeypatch):
    from csfm import cli

    monkeypatch.setattr(cli, "get_settings", lambda: asx_settings)
    result = CliRunner().invoke(cli.app, ["ingest", "asx-files"])
    assert result.exit_code != 0 and "at least one" in result.output


# ---------------------------------------------------------------------------
# an ambiguous header map must say so
# ---------------------------------------------------------------------------


def test_two_vendor_columns_mapped_to_one_name_is_a_clear_error(tmp_path):
    f = write_vendor_prices(
        tmp_path / "BHP.csv", pd.bdate_range("2022-01-03", periods=3), 40.0, 38.0
    )
    # only the raw close is mapped, so "Close" also becomes "close" and the two collide
    with pytest.raises(ValueError, match=r"BHP\.csv.*'close'.*--map"):
        load_prices_csv(f, {"Unadjusted Close": "close"})


def test_the_same_check_guards_master_and_fundamentals_files(tmp_path):
    pd.DataFrame({"symbol": ["A"], "Code": ["A"]}).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="symbol"):
        load_master_csv(tmp_path / "m.csv", {"Code": "symbol"})
    f = wide_csv(tmp_path / "f.csv")
    with pytest.raises(ValueError, match="report_date"):
        load_fundamentals_csv(f, {"currency": "report_date"})


def test_cli_turns_a_header_problem_into_a_usage_error_not_a_traceback(
    asx_settings, tmp_path, monkeypatch
):
    from csfm import cli

    monkeypatch.setattr(cli, "get_settings", lambda: asx_settings)
    folder = two_symbol_folder(tmp_path)
    result = CliRunner().invoke(
        cli.app, ["ingest", "asx-files", "--prices", str(folder), "--map", "Unadjusted Close=close"]
    )
    assert result.exit_code == 2 and "--map" in result.output
    assert "Traceback" not in result.output
