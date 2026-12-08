"""QSM-3: point-in-time ASX universe, liquidity floors, flags and per-date counts."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from csfm.data.asx.universe import (
    build_asx_eligibility,
    compute_pit_eligibility,
    eligibility_counts,
    eligible_mask,
    load_eligibility,
    log_counts,
    pit_market_cap,
    rebalance_dates,
    revenue_ttm_pit,
)
from csfm.data.store import ensure_dirs, write_parquet_partitioned

from ._asx_data import (
    Spec,
    core_specs,
    income_rows,
    make_master,
    make_prices,
    make_shares,
    small_pit,
)

NO_INCOME = pd.DataFrame()


def _run(s, specs, rebal=None, income=NO_INCOME, until=None):
    prices = make_prices(specs, index_symbol="XSO")
    if until is not None:
        prices = prices[prices["date"] <= pd.Timestamp(until)]
    cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
    rebal = rebal if rebal is not None else rebalance_dates(cal, "W-MON")
    return compute_pit_eligibility(prices, make_shares(specs), make_master(specs), income, rebal, s)


def _row(elig, symbol, date):
    r = elig[(elig["symbol"] == symbol) & (elig["date"] == pd.Timestamp(date))]
    assert len(r) == 1, f"{symbol} not present on {date}"
    return r.iloc[0]


@pytest.fixture
def s(asx_settings):
    return small_pit(asx_settings)


def test_top_names_by_market_cap_are_the_asx100_proxy(s):
    elig = _run(s, core_specs())
    d = "2022-03-07"
    top = elig[(elig["date"] == pd.Timestamp(d)) & elig["in_asx100_proxy"]]
    assert set(top["symbol"]) == {f"BIG{i}" for i in range(1, 6)}
    assert (top["reason"] == "asx100").all()
    # mid caps are inside the universe
    for i in range(1, 7):
        assert _row(elig, f"MID{i}", d)["eligible"]


def test_each_floor_has_its_own_reason(s):
    elig = _run(s, core_specs())
    d = "2022-03-07"
    assert _row(elig, "SMALL", d)["reason"] == "min_mcap"
    assert _row(elig, "PENNY", d)["reason"] == "min_price"
    assert _row(elig, "ILLIQ", d)["reason"] == "min_adv"
    assert _row(elig, "SPARSE", d)["reason"] == "sparse"


def test_suspended_name_goes_stale_then_disappears(s):
    elig = _run(s, core_specs())
    assert _row(elig, "SUSP", "2022-06-27")["eligible"]
    assert _row(elig, "SUSP", "2022-07-11")["reason"] == "stale"
    on_aug = elig[(elig["symbol"] == "SUSP") & (elig["date"] == pd.Timestamp("2022-08-15"))]
    assert on_aug.empty  # no price for over 20 days: no longer ranked at all


def test_new_listing_waits_for_history(s):
    elig = _run(s, core_specs())
    assert _row(elig, "NEWCO", "2022-11-28")["reason"] == "new_listing"
    assert _row(elig, "NEWCO", "2022-12-26")["eligible"]


def test_delisted_names_are_in_the_history_until_they_stop_trading(s):
    elig = _run(s, core_specs())
    assert _row(elig, "GONE", "2022-03-07")["eligible"]
    assert elig[(elig["symbol"] == "GONE") & (elig["date"] >= pd.Timestamp("2022-07-04"))].empty


def test_etfs_and_the_benchmark_are_never_in_the_universe(s):
    elig = _run(s, core_specs())
    assert "ETF1" not in set(elig["symbol"])
    assert "XSO" not in set(elig["symbol"])
    # the ETF is huge; if it were ranked it would have pushed BIG5 out of the proxy
    d = elig[elig["date"] == pd.Timestamp("2022-03-07")]
    assert d.loc[d["symbol"] == "BIG5", "in_asx100_proxy"].item()


def test_membership_is_rebuilt_from_information_known_at_each_date(s):
    """Truncate the data at D: every eligibility row on or before D must be unchanged.

    The full panel also contains a future share issue, a future volume spike and
    a future listing, so any look-ahead would change an earlier row.
    """
    base = core_specs()
    for sp in base:
        if sp.symbol == "MID1":
            sp.extra_shares = [("2022-09-15", sp.shares * 10)]  # published after D
    cutoff = pd.Timestamp("2022-08-01")
    full = _run(s, base)
    cut = _run(s, base, until=cutoff)
    a = full[full["date"] <= cutoff].reset_index(drop=True)
    b = cut[cut["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False)


def test_share_count_counts_only_once_published(s):
    sp = Spec("LATE", shares_published="2022-06-01")
    specs = [*core_specs(), sp]
    elig = _run(s, specs)
    assert _row(elig, "LATE", "2022-05-23")["reason"] == "no_mcap"
    assert _row(elig, "LATE", "2022-06-13")["eligible"]


def _falling_big5(specs):
    """BIG5 is republished with fewer shares: rank 5 -> 6 on 1 Apr, then rank 11 on 1 Jul.

    The July count is published twice, because the median-of-three share count
    only adopts a new level once a second count confirms it.
    """
    big5 = next(x for x in specs if x.symbol == "BIG5")
    big5.extra_shares = [
        ("2022-04-01", 2.375e7),  # cap 4.75e8
        ("2022-06-15", 1.75e7),  # cap 3.5e8, not yet confirmed
        ("2022-07-01", 1.75e7),
    ]
    return specs


def test_hysteresis_keeps_a_name_excluded_until_it_clearly_leaves_the_index(s):
    elig = _run(s, _falling_big5(core_specs()))
    assert _row(elig, "BIG5", "2022-03-07")["in_asx100_proxy"]
    after_drop = _row(elig, "BIG5", "2022-04-11")
    assert after_drop["mcap_rank"] == 6
    assert after_drop["in_asx100_proxy"] and after_drop["reason"] == "asx100"  # 6 <= 5 + 2
    assert _row(elig, "MID1", "2022-04-11")["in_asx100_proxy"]  # promoted to rank 5
    assert _row(elig, "MID2", "2022-04-11")["eligible"]  # rank 7 but never inside: stays out
    late = _row(elig, "BIG5", "2022-07-11")
    assert late["mcap_rank"] > 5 + 2
    assert not late["in_asx100_proxy"] and late["eligible"]  # clearly below the buffer


def test_without_a_buffer_a_name_leaves_the_proxy_at_the_first_rank_past_the_cutoff(s):
    s.universe.pit.index_rank_buffer = 0
    elig = _run(s, _falling_big5(core_specs()))
    r = _row(elig, "BIG5", "2022-04-11")
    assert r["mcap_rank"] == 6 and not r["in_asx100_proxy"] and r["eligible"]


def test_a_name_back_after_a_long_gap_needs_a_fresh_year_of_history(s):
    specs = core_specs()
    mid = next(x for x in specs if x.symbol == "MID2")
    specs.append(Spec("GAP", shares=mid.shares, first="2020-01-01", last="2022-12-30"))
    prices = make_prices(specs, index_symbol="XSO")
    in_gap = (prices["symbol"] == "GAP") & prices["date"].between("2021-01-01", "2021-06-30")
    prices = prices[~in_gap]  # six months with no price: reused code or long halt
    cal = pd.DatetimeIndex(sorted(prices["date"].unique()))
    rebal = rebalance_dates(cal[cal >= "2022-01-01"], "W-MON")
    elig = compute_pit_eligibility(
        prices, make_shares(specs), make_master(specs), NO_INCOME, rebal, s
    )
    assert _row(elig, "GAP", "2022-03-07")["reason"] == "new_listing"  # 2020 history ignored
    assert _row(elig, "GAP", "2022-08-01")["reason"] != "new_listing"  # a year since 1 Jul 2021


def test_pre_revenue_resources_and_biotech_are_flagged_and_excluded(s):
    specs = core_specs()
    specs += [
        Spec("MINE", sector="Materials", industry="Gold", shares=2.3e8),
        Spec("BIOX", sector="Health Care", industry="Biotechnology", shares=2.25e8),
        Spec("PRODUCER", sector="Materials", industry="Gold", shares=2.28e8),
    ]
    income = pd.concat(
        [
            income_rows(
                "PRODUCER", [("2021-06-30", "2021-08-31", 3e7), ("2021-12-31", "2022-02-25", 3e7)]
            ),
            income_rows(
                "MINE", [("2021-06-30", "2021-08-31", 0.0), ("2021-12-31", "2022-02-25", 0.0)]
            ),
        ]
    )
    elig = _run(s, specs, income=income)
    d = "2022-03-07"
    mine, bio, prod = _row(elig, "MINE", d), _row(elig, "BIOX", d), _row(elig, "PRODUCER", d)
    assert mine["is_resource"] and mine["is_pre_revenue"] and mine["reason"] == "pre_revenue"
    assert bio["is_biotech"] and bio["is_pre_revenue"] and bio["reason"] == "pre_revenue"
    assert prod["is_resource"] and not prod["is_pre_revenue"] and prod["eligible"]
    # an ordinary industrial is never flagged
    assert not _row(elig, "MID1", d)["is_pre_revenue"]


def test_revenue_is_only_known_after_it_is_reported(s):
    specs = [*core_specs(), Spec("MINE", sector="Materials", industry="Gold", shares=2.3e8)]
    income = income_rows(
        "MINE", [("2021-06-30", "2021-08-31", 3e7), ("2021-12-31", "2022-03-01", 3e7)]
    )
    elig = _run(s, specs, income=income)
    assert _row(elig, "MINE", "2022-02-21")["is_pre_revenue"]  # H2 not reported yet
    assert not _row(elig, "MINE", "2022-03-07")["is_pre_revenue"]


def test_flags_without_exclusion_leave_the_names_in(s):
    s.universe.pit.exclude_pre_revenue_resources_biotech = False
    specs = [*core_specs(), Spec("MINE", sector="Materials", industry="Gold", shares=2.3e8)]
    elig = _run(s, specs)
    r = _row(elig, "MINE", "2022-03-07")
    assert r["is_pre_revenue"] and r["eligible"]


def test_revenue_ttm_needs_every_period_in_the_year(s):
    income = income_rows(
        "A", [("2021-06-30", "2021-08-31", 10.0), ("2021-12-31", "2022-02-25", 5.0)]
    )
    out = revenue_ttm_pit(income, s)
    assert out["revenue_ttm"].isna().iloc[0]  # one half-year is not a trailing year
    assert out["revenue_ttm"].iloc[1] == 15.0
    assert out["available_from"].iloc[1] == pd.Timestamp("2022-02-26")  # report date + 1 day buffer


def test_counts_per_rebalance_date_are_logged_and_thin_dates_warn(s, caplog):
    elig = _run(s, core_specs())
    counts = eligibility_counts(elig)
    assert counts["eligible"].between(1, 20).all()
    assert {"listed", "in_asx100_proxy", "eligible", "out_min_mcap", "out_asx100"} <= set(
        counts.columns
    )
    row = counts[counts["date"] == pd.Timestamp("2022-03-07")].iloc[0]
    assert row["eligible"] == 6 + 2  # six MID names + GONE and SUSP (both still trading in March)
    assert row["in_asx100_proxy"] == 5
    with caplog.at_level(logging.INFO, logger="csfm"):
        log_counts(counts, min_names=100)
    assert any("Eligible names per rebalance date" in m for m in caplog.messages)
    assert any("fewer than 100 eligible names" in m for m in caplog.messages)


def test_eligible_mask_carries_the_last_rebalance_forward_only(s):
    elig = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-01-03", "2022-01-03", "2022-01-10", "2022-01-10"]),
            "symbol": ["A", "B", "A", "B"],
            "eligible": [True, False, False, True],
        }
    )
    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2021-12-31"), "A"),  # before the first rebalance
            (pd.Timestamp("2022-01-03"), "A"),
            (pd.Timestamp("2022-01-07"), "A"),  # still the 3 Jan decision
            (pd.Timestamp("2022-01-07"), "B"),
            (pd.Timestamp("2022-01-10"), "A"),  # new decision
            (pd.Timestamp("2022-01-12"), "B"),
        ],
        names=["date", "symbol"],
    )
    assert eligible_mask(idx, elig).tolist() == [False, True, True, False, False, True]


def test_rebalance_dates_snap_to_the_next_trading_day():
    days = pd.bdate_range("2021-12-20", "2022-03-31")
    days = days[days != pd.Timestamp("2022-01-03")]  # 3 Jan is a holiday
    rebal = rebalance_dates(pd.DatetimeIndex(days), "BMS")
    assert list(rebal) == [pd.Timestamp(d) for d in ("2022-01-04", "2022-02-01", "2022-03-01")]


def test_pit_market_cap_uses_published_share_counts(s):
    sp = Spec("X", price=2.0, shares=1e8, extra_shares=[("2022-06-01", 3e8)])
    mc = pit_market_cap(make_prices([sp]), make_shares([sp]), s).set_index("date")["mcap"]
    assert mc.loc["2022-06-01"] == 2e8  # published that day: not usable until the next
    assert mc.loc["2022-06-02"] == 6e8  # report date + 1 day buffer


def test_a_one_off_bad_share_count_is_outvoted_by_its_neighbours(s):
    # EODHD-style glitch: one report says 1,600 shares, the next is back to normal
    sp = Spec(
        "X",
        price=2.0,
        shares=1e8,
        extra_shares=[("2022-03-01", 1e8), ("2022-06-01", 1.6e3), ("2022-09-01", 1e8)],
    )
    mc = pit_market_cap(make_prices([sp]), make_shares([sp]), s).set_index("date")["mcap"]
    assert mc.loc["2022-07-01"] == 2e8
    assert (mc.dropna() > 0).all()


def test_end_to_end_build_writes_eligibility_and_counts(s):
    specs = core_specs()
    prices = make_prices(specs, index_symbol="XSO")
    prices["year"] = prices["date"].dt.year
    ensure_dirs(s)
    write_parquet_partitioned(prices, s.data.prices_dir, ["symbol", "year"])
    make_master(specs).to_parquet(s.data.security_master_path, index=False)
    write_parquet_partitioned(make_shares(specs), f"{s.data.fundamentals_dir}/shares", ["symbol"])
    s.universe.start_date, s.universe.end_date = "2022-01-01", "2022-12-31"

    elig = build_asx_eligibility(s)
    assert not elig.empty
    loaded = load_eligibility(s)
    assert len(loaded) == len(elig)
    counts = pd.read_csv(s.data.universe_counts_path)
    assert len(counts) == elig["date"].nunique()
    assert counts["eligible"].min() >= 1


def test_old_style_sector_names_load_as_their_gics_sector(s):
    from csfm.data.asx.universe import load_security_master

    ensure_dirs(s)
    master = make_master(core_specs())
    master.loc[master.index[:2], "sector"] = ["Basic Materials", "Healthcare"]
    master.to_parquet(s.data.security_master_path, index=False)
    assert list(load_security_master(s)["sector"].iloc[:2]) == ["Materials", "Health Care"]


def test_asx_coverage_universe_comes_from_the_master(s):
    from csfm.data.universe import build_universe

    specs = core_specs()
    ensure_dirs(s)
    make_master(specs).to_parquet(s.data.security_master_path, index=False)
    s.universe.start_date, s.universe.end_date = "2022-01-01", "2022-12-31"
    uni = build_universe(s)
    assert "ETF1" not in set(uni["symbol"])
    assert {"GONE", "MID1", "BIG1"} <= set(uni["symbol"])
    assert uni["symbol"].is_unique
    gone = uni[uni["symbol"] == "GONE"].iloc[0]
    assert gone["end_date"] == pd.Timestamp("2022-05-31")
    assert np.all(uni["start_date"] <= uni["end_date"])


def test_large_cap_mode_keeps_the_top_n_by_value_traded_even_without_a_share_count(s):
    s.universe.pit.include_top_n_by_adv = 6
    specs = [*core_specs(), Spec("NOCAP", price=20.0, volume=2e6, shares_published="2023-06-01")]
    elig = _run(s, specs)
    d = "2022-03-07"
    assert _row(elig, "NOCAP", d)["eligible"]  # ranked on value traded, no market cap needed
    assert elig.loc[elig["date"] == pd.Timestamp(d), "in_asx100_proxy"].sum() == 6
    for i in range(1, 7):
        assert _row(elig, f"MID{i}", d)["reason"] == "outside_top_n"
