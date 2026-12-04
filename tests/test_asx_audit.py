"""QSM-2 acceptance checks: each one must be able to pass, and each one must be able to fail."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from csfm.data.asx import audit
from csfm.data.asx.audit import (
    benchmark_check,
    delisting_spot_check,
    history_check,
    mcap_continuity_check,
    reporting_check,
    run_audit,
    survivorship_check,
    ticker_reuse_check,
    write_report,
)
from csfm.data.asx.fundamentals import replace_symbol_partitions
from csfm.data.store import ensure_dirs

from ._asx_data import Spec, make_prices, make_shares

LONG = {"first": "2012-01-03", "last": "2023-01-02"}  # ~11 years


def prices_for(specs: list[Spec], index: str | None = None) -> pd.DataFrame:
    return make_prices(specs, index_symbol=index)


# ---------------------------------------------------------------------------
# history
# ---------------------------------------------------------------------------


def test_ten_years_of_history_passes():
    c = history_check(prices_for([Spec("AAA", **LONG)]))
    assert c.status == "pass" and c.data["years"] >= 10


def test_under_ten_years_fails_and_says_how_short():
    c = history_check(prices_for([Spec("AAA", first="2018-01-02", last="2023-01-02")]))
    assert c.status == "fail" and "need 10" in c.detail


def test_history_counts_symbols_per_year():
    c = history_check(
        prices_for([Spec("AAA", **LONG), Spec("BBB", first="2020-01-02", last="2023-01-02")])
    )
    per_year = c.data["symbols_per_year"]
    assert per_year[2015] == 1 and per_year[2021] == 2


def test_an_empty_store_fails_every_price_check():
    empty = pd.DataFrame(columns=["date", "symbol"])
    empty["date"] = pd.to_datetime(empty["date"])
    for check in (
        history_check(empty),
        survivorship_check(empty),
        delisting_spot_check(empty, ["A"], 1),
    ):
        assert check.status == "fail"
    assert benchmark_check(empty, "XSO").status == "fail"


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


def test_benchmark_present_and_missing():
    px = prices_for([Spec("AAA", **LONG)], index="XSO")
    assert benchmark_check(px, "XSO").status == "pass"
    missing = benchmark_check(px, "XJO")
    assert missing.status == "fail" and "XJO is not in the price store" in missing.detail


# ---------------------------------------------------------------------------
# survivorship and the delisting spot check
# ---------------------------------------------------------------------------


def survivors_and_dead(n_dead: int, n_alive: int = 19) -> pd.DataFrame:
    alive = [Spec(f"LIVE{i}", **LONG) for i in range(n_alive)]
    dead = [Spec(f"DEAD{i}", first="2012-01-03", last="2018-06-29") for i in range(n_dead)]
    return prices_for([*alive, *dead])


def test_survivorship_passes_when_enough_symbols_stop_trading():
    c = survivorship_check(survivors_and_dead(n_dead=1, n_alive=19))  # exactly 5%
    assert c.status == "pass" and c.data["delisted"] == 1


def test_a_survivors_only_download_fails_survivorship():
    c = survivorship_check(survivors_and_dead(n_dead=0))
    assert c.status == "fail" and c.data["delisted"] == 0


def test_a_name_that_stopped_a_few_days_early_is_not_called_delisted():
    px = prices_for([Spec("A", **LONG), Spec("B", first="2012-01-03", last="2022-12-20")])
    assert survivorship_check(px).data["delisted"] == 0  # within the 30-day staleness window


def test_spot_check_counts_only_found_names_that_stopped_trading():
    px = prices_for(
        [
            Spec("DSH", first="2012-01-03", last="2016-05-31"),
            Spec("ARI", first="2012-01-03", last="2015-03-31"),
            Spec("VAH", first="2012-01-03", last="2020-04-30"),
            Spec("HSO", **LONG),  # present but still trading: does not count
            # SRX is missing entirely: does not count
        ]
    )
    c = delisting_spot_check(px, ["DSH", "ARI", "VAH", "HSO", "SRX"], min_found=3)
    assert c.status == "pass" and "3 of 5" in c.detail
    rows = {r["code"]: r for r in c.data["rows"]}
    assert rows["HSO"]["found"] and not rows["HSO"]["stops_trading"]
    assert not rows["SRX"]["found"]
    assert (
        delisting_spot_check(px, ["DSH", "ARI", "VAH", "HSO", "SRX"], min_found=4).status == "fail"
    )


def test_spot_check_detail_names_each_code_and_its_state():
    px = prices_for([Spec("DSH", first="2012-01-03", last="2016-05-31"), Spec("HSO", **LONG)])
    c = delisting_spot_check(px, ["DSH", "HSO", "SRX"], min_found=1)
    assert "DSH (last 2016-05-31)" in c.detail
    assert "HSO (still trading)" in c.detail and "SRX (missing)" in c.detail


# ---------------------------------------------------------------------------
# reused tickers, market-cap continuity
# ---------------------------------------------------------------------------


def test_ticker_reuse_flags_a_long_gap_inside_one_symbol():
    a = prices_for([Spec("REU", first="2012-01-03", last="2015-12-31")])
    b = prices_for([Spec("REU", first="2016-09-01", last="2019-12-31")])  # 8 month gap
    c = ticker_reuse_check(pd.concat([a, b], ignore_index=True))
    assert c.status == "warn" and c.data["symbols"] == ["REU"]


def test_ticker_reuse_ignores_ordinary_holidays():
    assert ticker_reuse_check(prices_for([Spec("AAA", **LONG)])).status == "pass"


def mcap_frame(values: list[float], symbol: str = "AAA") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2022-01-03", periods=len(values)),
            "symbol": symbol,
            "mcap": values,
        }
    )


def test_a_smooth_market_cap_series_passes():
    assert mcap_continuity_check(mcap_frame(list(np.linspace(1e8, 1.2e8, 300)))).status == "pass"


def test_a_unit_mismatch_jump_is_flagged():
    values = [1e8] * 100 + [1e11] * 100  # a x1000 step, e.g. thousands vs units
    c = mcap_continuity_check(mcap_frame(values))
    assert c.status == "warn" and c.data["jumps"] == 1 and "AAA" in c.detail
    flip = [1e8, 1e11] * 100
    assert mcap_continuity_check(mcap_frame(flip)).status == "warn"


def test_one_bad_symbol_among_many_is_tolerated_but_a_cluster_is_not():
    clean = [mcap_frame(list(np.linspace(1e8, 1.1e8, 250)), f"S{i:03d}") for i in range(100)]
    one_bad = mcap_frame([1e8] * 125 + [1e11] * 125, "BAD")
    assert mcap_continuity_check(pd.concat([*clean, one_bad])).status == "pass"  # 1 of 101
    many_bad = [mcap_frame([1e8] * 125 + [1e11] * 125, f"B{i}") for i in range(5)]
    c = mcap_continuity_check(pd.concat([*clean, *many_bad]))
    assert c.status == "warn" and c.data["symbols_affected"] == 5


def test_missing_market_caps_warn_rather_than_pass():
    assert mcap_continuity_check(mcap_frame([np.nan, np.nan])).status == "warn"


# ---------------------------------------------------------------------------
# report dates
# ---------------------------------------------------------------------------


def income(n: int = 10, missing: int = 0, lag_days: int = 55) -> pd.DataFrame:
    pe = pd.date_range("2018-06-30", periods=n, freq="6ME")
    rd = pe + pd.Timedelta(days=lag_days)
    df = pd.DataFrame(
        {
            "symbol": "AAA",
            "fiscalDateEnding": pe,
            "reportedDate": rd,
            "frequency": "semiannual",
            "totalRevenue": 1.0,
        }
    )
    df.loc[df.index[:missing], "reportedDate"] = pd.NaT
    return df


def test_report_date_coverage_passes_at_or_above_ninety_percent():
    assert reporting_check(income(10, missing=1), {"AAA"}).status == "pass"
    c = reporting_check(income(10, missing=2), {"AAA"})
    assert c.status == "fail" and c.data["coverage"] == pytest.approx(0.8)


def test_reporting_check_reports_the_median_lag_and_cadence():
    c = reporting_check(income(10), {"AAA", "BBB"})
    assert c.data["median_lag_days"] == 55.0 and c.data["cadence"] == {"semiannual": 10}
    assert "fundamentals for 1 of 2 price symbols" in c.detail


def test_no_income_rows_fails():
    assert reporting_check(pd.DataFrame(), {"AAA"}).status == "fail"


def test_income_without_a_report_date_column_fails_instead_of_crashing():
    df = income(4).drop(columns=["reportedDate"])
    c = reporting_check(df, {"AAA"})
    assert c.status == "fail" and c.data["coverage"] == 0.0


def test_report_dates_that_are_all_missing_fail():
    c = reporting_check(income(6, missing=6), {"AAA"})
    assert c.status == "fail" and c.data["median_lag_days"] is None


# ---------------------------------------------------------------------------
# the whole audit on stores
# ---------------------------------------------------------------------------


def write_stores(s, *, with_benchmark: bool = True, delisted: int = 6, reports: bool = True):
    """Prices, shares, income and master for a synthetic market that should pass."""
    ensure_dirs(s)
    codes = ["DSH", "ARI", "VAH", "HSO", "SRX", "AIO", "FXJ"][:delisted]
    specs = [Spec(f"LIVE{i}", shares=2e8, **LONG) for i in range(14)] + [
        Spec(c, shares=2e8, first="2012-01-03", last="2017-06-30") for c in codes
    ]
    px = prices_for(specs, index="XSO" if with_benchmark else None)
    px["year"] = px["date"].dt.year
    replace_symbol_partitions(px, Path(s.data.prices_dir), ["symbol", "year"])

    sh = make_shares(specs)
    sh["fiscalDateEnding"] = pd.Timestamp("2011-12-31")
    sh["reportedDate"] = pd.Timestamp("2012-02-29")
    replace_symbol_partitions(sh, Path(s.data.fundamentals_dir) / "shares", ["symbol"])

    inc = pd.concat([income(10, lag_days=55).assign(symbol=sp.symbol) for sp in specs])
    if not reports:
        inc["reportedDate"] = pd.NaT
    replace_symbol_partitions(inc, Path(s.data.fundamentals_dir) / "income", ["symbol"])

    master = pd.DataFrame({"symbol": [sp.symbol for sp in specs], "sector": "Industrials"})
    Path(s.data.security_master_path).parent.mkdir(parents=True, exist_ok=True)
    master.to_parquet(s.data.security_master_path, index=False)


def by_name(checks):
    return {c.name: c for c in checks}


def test_a_clean_dataset_passes_every_check(asx_settings):
    write_stores(asx_settings)
    checks = by_name(run_audit(asx_settings))
    assert {c.status for c in checks.values()} == {"pass"}, {k: v.detail for k, v in checks.items()}
    assert set(checks) == {
        "history",
        "benchmark",
        "survivorship",
        "delistings",
        "ticker_reuse",
        "market_cap",
        "reporting",
        "security_master",
    }


def test_missing_benchmark_and_too_few_delistings_each_fail_on_their_own(asx_settings):
    write_stores(asx_settings, with_benchmark=False, delisted=4)
    checks = by_name(run_audit(asx_settings))
    assert checks["benchmark"].status == "fail"
    assert checks["delistings"].status == "fail"  # 4 of 7 named, need 5
    assert checks["history"].status == "pass" and checks["reporting"].status == "pass"


def test_report_dates_missing_everywhere_fail_reporting(asx_settings):
    write_stores(asx_settings, reports=False)
    assert by_name(run_audit(asx_settings))["reporting"].status == "fail"


def test_an_empty_store_audits_without_raising(asx_settings):
    checks = by_name(run_audit(asx_settings))
    assert checks["history"].status == "fail" and checks["security_master"].status == "fail"
    assert checks["market_cap"].status == "warn"


def test_report_is_written_as_json(asx_settings):
    write_stores(asx_settings)
    path = write_report(asx_settings, run_audit(asx_settings))
    data = json.loads(path.read_text())
    assert {r["name"] for r in data} >= {"history", "reporting"}
    assert all(r["status"] in {"pass", "warn", "fail"} for r in data)


def test_cli_exits_non_zero_when_a_check_fails(asx_settings, monkeypatch):
    from csfm import cli

    monkeypatch.setattr(cli, "get_settings", lambda: asx_settings)
    runner = CliRunner()
    write_stores(asx_settings, with_benchmark=False)
    bad = runner.invoke(cli.app, ["data", "audit"])
    assert bad.exit_code == 1 and "benchmark" in bad.output
    write_stores(asx_settings)
    good = runner.invoke(cli.app, ["data", "audit"])
    assert good.exit_code == 0, good.output


def test_thresholds_are_the_documented_ones():
    assert audit.MIN_SURVIVORSHIP_SHARE == 0.05 and audit.MIN_REPORT_DATE_COVERAGE == 0.90
    assert audit.STALE_DAYS == 30 and audit.REUSE_GAP_DAYS == 180
