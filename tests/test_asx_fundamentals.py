"""QSM-2: report-date fundamentals, half-year derivation and factor availability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csfm.data.asx.fundamentals import (
    availability_date,
    derive_half_years,
    normalise_fundamentals,
    validate_wide,
    write_fundamentals,
)
from csfm.data.asx.schema import ALL_ITEMS
from csfm.data.store import ensure_dirs, read_parquet_dataset
from csfm.factors.fundamental import FUNDAMENTAL_FACTORS, compute_fundamental_factors


def wide_rows(symbol: str, rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        base = {"symbol": symbol, "currency": "AUD", **dict.fromkeys(ALL_ITEMS, np.nan)}
        out.append({**base, **r})
    return pd.DataFrame(out)


def half(period_end, report_date, months=6, **items) -> dict:
    return {
        "period_end": pd.Timestamp(period_end),
        "report_date": pd.Timestamp(report_date) if report_date else pd.NaT,
        "period_months": months,
        **items,
    }


# ---------------------------------------------------------------------------
# availability
# ---------------------------------------------------------------------------


def test_report_date_plus_buffer_replaces_the_fixed_lag(asx_settings):
    pe = pd.Series(pd.to_datetime(["2021-12-31"]))
    rd = pd.Series(pd.to_datetime(["2022-02-24"]))
    assert availability_date(pe, rd, asx_settings).iloc[0] == pd.Timestamp("2022-02-25")


@pytest.mark.parametrize("report", [None, "2021-12-01"])  # no report date, or one before period end
def test_missing_or_impossible_report_date_falls_back_to_the_lag(asx_settings, report):
    pe = pd.Series(pd.to_datetime(["2021-12-31"]))
    rd = pd.Series(pd.to_datetime([report]))
    expected = pd.Timestamp("2021-12-31") + pd.Timedelta(days=90)
    assert availability_date(pe, rd, asx_settings).iloc[0] == expected


def test_us_default_ignores_report_dates(tmp_settings):
    pe = pd.Series(pd.to_datetime(["2021-12-31"]))
    rd = pd.Series(pd.to_datetime(["2022-02-24"]))
    assert availability_date(pe, rd, tmp_settings).iloc[0] == pd.Timestamp("2022-03-31")


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_validation_drops_foreign_currency_and_bad_periods(asx_settings):
    w = wide_rows(
        "ABC",
        [
            half("2021-12-31", "2022-02-24", totalRevenue=1.0),
            half("2021-12-31", "2022-02-24", totalRevenue=2.0, currency="USD")
            | {"period_months": 6},
            half("2021-06-30", "2021-08-30", months=5),  # not 3 / 6 / 12
        ],
    )
    w.loc[1, "currency"] = "USD"
    clean, stats = validate_wide(w, asx_settings)
    assert len(clean) == 1 and clean["totalRevenue"].iloc[0] == 1.0
    assert stats["non_target_currency"] == 1 and stats["bad_rows"] == 1


def test_a_foreign_currency_reporter_keeps_its_share_count_but_not_its_money_items(asx_settings):
    w = wide_rows(
        "BHP",
        [
            half("2021-12-31", "2022-02-24", totalRevenue=5e9, shares_outstanding=5e9),
            half("2022-06-30", "2022-08-24", totalRevenue=6e9),  # nothing currency-free
        ],
    )
    w["currency"] = "USD"
    clean, stats = validate_wide(w, asx_settings)
    assert len(clean) == 1 and stats["non_target_currency"] == 2
    assert clean["shares_outstanding"].iloc[0] == 5e9
    assert np.isnan(clean["totalRevenue"].iloc[0])


def test_a_report_dated_before_its_period_is_blanked_not_trusted(asx_settings):
    w = wide_rows("ABC", [half("2021-12-31", "2021-11-01", totalRevenue=1.0)])
    clean, stats = validate_wide(w, asx_settings)
    assert clean["report_date"].isna().all() and stats["report_before_period_end"] == 1


def test_restatements_keep_the_first_reported_figures(asx_settings):
    w = wide_rows(
        "ABC",
        [
            half("2021-12-31", "2022-02-24", totalRevenue=100.0),
            half("2021-12-31", "2022-08-30", totalRevenue=90.0),  # restated later
        ],
    )
    clean, stats = validate_wide(w, asx_settings)
    assert clean["totalRevenue"].tolist() == [100.0]
    assert clean["report_date"].iloc[0] == pd.Timestamp("2022-02-24")
    assert stats["restatements_removed"] == 1


def test_missing_key_columns_raise(asx_settings):
    with pytest.raises(ValueError, match="report_date"):
        validate_wide(pd.DataFrame({"symbol": ["A"], "period_end": ["2021-12-31"]}), asx_settings)


# ---------------------------------------------------------------------------
# half-year derivation
# ---------------------------------------------------------------------------


def _fy_and_h1(**h1_items):
    return wide_rows(
        "ABC",
        [
            half(
                "2021-12-31",
                "2022-02-24",
                totalRevenue=40.0,
                netIncome=4.0,
                totalAssets=480.0,
                **h1_items,
            ),
            half(
                "2022-06-30",
                "2022-08-26",
                months=12,
                totalRevenue=100.0,
                netIncome=12.0,
                totalAssets=520.0,
                shares_outstanding=9e7,
            ),
        ],
    )


def test_second_half_is_full_year_minus_first_half(asx_settings):
    clean, _ = validate_wide(_fy_and_h1(), asx_settings)
    out, stats = derive_half_years(clean)
    h2 = out[(out["period_months"] == 6) & out["derived"]].iloc[0]
    assert h2["period_end"] == pd.Timestamp("2022-06-30")
    assert h2["totalRevenue"] == 60.0 and h2["netIncome"] == 8.0
    assert h2["report_date"] == pd.Timestamp("2022-08-26")  # the full-year report date
    assert (
        h2["totalAssets"] == 520.0 and h2["shares_outstanding"] == 9e7
    )  # stocks are not differenced
    assert stats == {"h2_derived": 1, "h2_missing_h1": 0, "h2_already_present": 0}


def test_full_year_without_its_first_half_keeps_the_balance_sheet_only(asx_settings):
    w = _fy_and_h1().iloc[[1]]
    out, stats = derive_half_years(validate_wide(w, asx_settings)[0])
    h2 = out[out["derived"]].iloc[0]
    assert np.isnan(h2["totalRevenue"]) and h2["totalAssets"] == 520.0
    assert stats["h2_missing_h1"] == 1


def test_a_vendor_supplied_second_half_is_respected(asx_settings):
    w = pd.concat(
        [
            _fy_and_h1(),
            wide_rows("ABC", [half("2022-06-30", "2022-08-26", totalRevenue=61.0)]),
        ],
        ignore_index=True,
    )
    out, stats = derive_half_years(validate_wide(w, asx_settings)[0])
    assert stats["h2_already_present"] == 1 and not out["derived"].any()
    assert (out["totalRevenue"] == 61.0).sum() == 1


def test_first_half_is_matched_across_month_end_differences(asx_settings):
    w = _fy_and_h1()
    w.loc[0, "period_end"] = pd.Timestamp("2021-12-30")  # vendor uses the 30th, not the 31st
    _, stats = derive_half_years(validate_wide(w, asx_settings)[0])
    assert stats["h2_derived"] == 1


def test_repo_datasets_use_the_alpha_vantage_vocabulary(asx_settings):
    datasets, _ = normalise_fundamentals(_fy_and_h1(), asx_settings)
    assert set(datasets) == {"income", "balance", "cashflow", "earnings", "shares"}
    inc = datasets["income"]
    assert {"symbol", "fiscalDateEnding", "reportedDate", "frequency", "totalRevenue"} <= set(inc)
    assert set(inc["frequency"]) == {"semiannual", "annual"}
    sh = datasets["shares"]
    assert sh["shares_outstanding"].notna().all() and set(sh["frequency"]) <= {
        "semiannual",
        "annual",
    }


def test_writing_fundamentals_twice_does_not_duplicate_rows(asx_settings):
    ensure_dirs(asx_settings)
    datasets, _ = normalise_fundamentals(_fy_and_h1(), asx_settings)
    write_fundamentals(asx_settings, datasets)
    n = len(read_parquet_dataset(f"{asx_settings.data.fundamentals_dir}/income"))
    write_fundamentals(asx_settings, datasets)
    assert len(read_parquet_dataset(f"{asx_settings.data.fundamentals_dir}/income")) == n


# ---------------------------------------------------------------------------
# the factor pipeline sees a value only from its report date
# ---------------------------------------------------------------------------

PERIODS = [
    ("2020-12-31", "2021-02-26", 50.0),
    ("2021-06-30", "2021-08-27", 50.0),
    ("2021-12-31", "2022-02-25", 150.0),  # revenue jumps: TTM goes 100 -> 200
    ("2022-06-30", "2022-08-26", 150.0),
]


def _statements(report_dates: bool = True, missing_report_for: str | None = None):
    rows = []
    for pe, rd, rev in PERIODS:
        rows.append(
            half(
                pe,
                None if (not report_dates or pe == missing_report_for) else rd,
                totalRevenue=rev,
                grossProfit=rev * 0.4,
                ebit=rev * 0.2,
                netIncome=rev * 0.1,
                interestExpense=1.0,
                totalAssets=1000.0,
                totalShareholderEquity=400.0,
                totalLiabilities=600.0,
                shortLongTermDebtTotal=10.0,
                longTermDebt=20.0,
                cashAndCashEquivalentsAtCarryingValue=30.0,
                operatingCashflow=rev * 0.15,
                capitalExpenditures=5.0,
                dividendPayout=2.0,
                reportedEPS=0.1,
                shares_outstanding=1e6,
            )
        )
    return wide_rows("AAA", rows)


def _prices() -> pd.DataFrame:
    days = pd.bdate_range("2021-01-04", "2022-12-30")
    px = 2.0 + 0.001 * np.arange(len(days))
    return pd.DataFrame({"date": days, "symbol": "AAA", "close": px, "adj_close": px})


def _factors(s, wide, mcap=True):
    datasets, _ = normalise_fundamentals(wide, s)
    prices = _prices()
    mcap_daily = prices.assign(mcap=prices["close"] * 1e6)[["date", "symbol", "mcap"]]
    return compute_fundamental_factors(
        s,
        pd.DataFrame(),
        datasets["income"],
        datasets["balance"],
        datasets["cashflow"],
        datasets["earnings"],
        prices,
        mcap_daily=mcap_daily if mcap else None,
    ), prices


def _at(df, d):
    return df.xs("AAA", level="symbol").loc[d]


def test_a_new_half_year_appears_on_its_report_date_not_before(asx_settings):
    f, prices = _factors(asx_settings, _statements())
    px = prices.set_index("date")["close"]

    def ttm_revenue(d):  # recover TTM revenue from sales_yield = ttm / market cap
        return _at(f, d)["sales_yield"] * px.loc[d] * 1e6

    assert ttm_revenue("2022-02-25") == pytest.approx(100.0)  # report out that day: buffer day
    assert ttm_revenue("2022-02-28") == pytest.approx(200.0)  # first trading day after
    assert np.isnan(_at(f, "2021-08-27")["sales_yield"])  # first TTM not yet public
    assert ttm_revenue("2021-08-30") == pytest.approx(100.0)  # two halves needed for a TTM


def test_the_fixed_lag_would_have_shown_it_later(asx_settings):
    asx_settings.factors.use_report_dates = False
    f, prices = _factors(asx_settings, _statements())
    px = prices.set_index("date")["close"]
    assert _at(f, "2022-02-28")["sales_yield"] * px.loc["2022-02-28"] * 1e6 == pytest.approx(100.0)
    assert _at(f, "2022-03-31")["sales_yield"] * px.loc["2022-03-31"] * 1e6 == pytest.approx(200.0)


def test_a_row_without_a_report_date_uses_the_lag_instead(asx_settings):
    f, prices = _factors(asx_settings, _statements(missing_report_for="2021-12-31"))
    px = prices.set_index("date")["close"]
    assert _at(f, "2022-02-28")["sales_yield"] * px.loc["2022-02-28"] * 1e6 == pytest.approx(100.0)
    assert _at(f, "2022-03-31")["sales_yield"] * px.loc["2022-03-31"] * 1e6 == pytest.approx(200.0)


def test_value_ratios_use_each_days_market_cap(asx_settings):
    f, prices = _factors(asx_settings, _statements())
    px = prices.set_index("date")["close"]
    a, b = "2022-09-01", "2022-10-03"
    assert px.loc[a] != px.loc[b]
    assert _at(f, a)["sales_yield"] * px.loc[a] == pytest.approx(
        _at(f, b)["sales_yield"] * px.loc[b]
    )
    assert _at(f, a)["sales_yield"] != _at(f, b)["sales_yield"]


def test_semiannual_ttm_adds_two_halves(asx_settings):
    f, _ = _factors(asx_settings, _statements())
    # ROE = net income TTM / average equity: (15 + 15) / 400 once the last two halves are in
    assert _at(f, "2022-09-01")["roe"] == pytest.approx((15.0 + 15.0) / 400.0)
    assert list(f.columns) == FUNDAMENTAL_FACTORS


def test_annual_mode_uses_audited_years_only_and_ignores_half_years(asx_settings):
    """The shipped ASX config: EODHD's half-years are unreliable, so only full years count."""
    asx_settings.factors.statement_frequency = "annual"
    common = {"totalShareholderEquity": 400.0, "totalAssets": 1000.0, "shares_outstanding": 1e6}
    wide = wide_rows(
        "AAA",
        [
            half("2021-06-30", "2021-08-27", months=12, totalRevenue=100.0, **common),
            half("2021-12-31", "2022-02-25", totalRevenue=999.0, **common),  # junk half-year
            half("2022-06-30", "2022-08-26", months=12, totalRevenue=300.0, **common),
        ],
    )
    f, prices = _factors(asx_settings, wide)
    px = prices.set_index("date")["close"]

    def ttm_revenue(d):
        return _at(f, d)["sales_yield"] * px.loc[d] * 1e6

    assert np.isnan(_at(f, "2021-08-27")["sales_yield"])  # report day: one-day buffer
    assert ttm_revenue("2022-03-31") == pytest.approx(100.0)  # the half-year changes nothing
    assert ttm_revenue("2022-08-29") == pytest.approx(300.0)
