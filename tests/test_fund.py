"""The pre-registered fund rules (docs/fund_rules.md), one behaviour per test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csfm.config import FundCfg
from csfm.portfolio.fund import (
    COST_PARTS,
    TURNOVER_REASONS,
    Market,
    apply_drift_policy,
    apply_fees,
    apply_limits,
    best_ideas,
    choose_weighting,
    liquidity_cap,
    pre_test_market,
    simulate,
    smoothed_ranks,
    target_weights,
    trade_cost,
)

F = FundCfg()


def names(n: int) -> list[str]:
    return [f"S{i:02d}" for i in range(n)]


def test_equal_weights_leave_ten_percent_cash():
    w = target_weights(names(20), F, tiered=False)
    assert np.isclose(w.sum(), 0.90) and np.allclose(w, 0.045)


def test_tiers_put_forty_percent_in_the_top_five():
    w = target_weights(names(22), F, tiered=True)
    assert np.isclose(w.iloc[:5].sum(), 0.40) and np.isclose(w.sum(), 0.90)
    assert np.isclose(w.iloc[5:15].sum(), 0.35)


def test_a_liquidity_cap_sends_the_shortfall_to_cash_first():
    book = names(20)
    cap = pd.Series(0.08, index=book)
    cap["S00"] = 0.02  # thin stock: 2.5 points short of its 4.5% target
    sector = pd.Series([f"sec{i}" for i in range(20)], index=book)
    t = apply_limits(target_weights(book, F, False), cap, sector, pd.Series(False, index=book), F)
    assert np.isclose(t["S00"], 0.02)
    assert np.isclose(t.sum(), 0.875)  # cash 12.5%, inside the 15% ceiling


def test_beyond_the_cash_ceiling_the_shortfall_is_shared():
    book = names(20)
    cap = pd.Series(0.08, index=book)
    cap[book[:4]] = 0.0  # four untradeable names: 18 points short
    sector = pd.Series([f"sec{i}" for i in range(20)], index=book)
    t = apply_limits(target_weights(book, F, False), cap, sector, pd.Series(False, index=book), F)
    assert np.isclose(t.sum(), 0.85)  # cash held at the 15% ceiling
    assert (t <= cap + 1e-12).all()


def test_sector_and_explorer_caps_hold():
    book = names(20)
    cap = pd.Series(0.08, index=book)
    sector = pd.Series(["Materials"] * 14 + ["Other"] * 6, index=book)
    explorer = pd.Series([True] * 12 + [False] * 8, index=book)
    t = apply_limits(target_weights(book, F, False), cap, sector, explorer, F)
    assert t[sector == "Materials"].sum() <= 0.50 + 1e-9
    assert t[explorer].sum() <= 0.40 + 1e-9


def test_liquidity_cap_is_ten_days_at_twenty_percent_of_adv():
    cap = liquidity_cap(pd.Series({"A": 1_000_000.0}), F)
    assert np.isclose(cap["A"], 1_000_000 * 0.2 * 10 / 50_000_000)  # 4%


def test_drift_inside_the_band_is_not_traded():
    target = pd.Series(0.045, index=names(20))
    current = target.copy()
    current["S00"] = 0.055  # +1.0 point: inside the 1.5 point band
    current["S01"] = 0.065  # +2.0 points: outside
    sector = pd.Series([f"sec{i}" for i in range(20)], index=target.index)
    new = apply_drift_policy(current, target, sector, pd.Series(False, index=target.index), F)
    assert new["S00"] == 0.055 and new["S01"] == 0.045


def test_cash_outside_its_band_forces_a_full_rebalance():
    target = pd.Series(0.045, index=names(20))
    current = target + 0.0049  # every name inside its band, but cash falls to 0.2%
    sector = pd.Series([f"sec{i}" for i in range(20)], index=target.index)
    new = apply_drift_policy(current, target, sector, pd.Series(False, index=target.index), F)
    pd.testing.assert_series_equal(new, target)


def test_trade_cost_splits_large_trades_and_has_a_spread_floor():
    delta = pd.Series({"A": 0.04})  # A$2m
    adv = pd.Series({"A": 1_000_000.0})  # needs 10 days at 20%
    vol, spread = pd.Series({"A": 0.03}), pd.Series({"A": 5.0})  # spread below the 20 bps floor
    cost = trade_cost(delta, adv, vol, spread, F)
    per_unit = 10e-4 + 20e-4 + 0.5 * 0.03 * np.sqrt(0.2)
    assert np.isclose(cost, 0.04 * per_unit)
    doubled = trade_cost(delta, adv, vol, spread, F.model_copy(update={"cost_multiplier": 2.0}))
    assert np.isclose(doubled, 2 * cost)


def _periods(rets, bench, start="2021-01-04"):
    starts = pd.date_range(start, periods=len(rets), freq="MS")
    ends = starts + pd.offsets.MonthBegin(1)
    return pd.DataFrame({"start": starts, "end": ends, "ret": rets, "bench": bench})


def test_performance_fee_only_on_outperformance_above_the_high_water_mark():
    f = F.model_copy(update={"mgmt_fee": 0.0})
    # Feb-Jun 2021: +10% vs a flat benchmark -> fee settled on the June period.
    # FY22: -5%, then back exactly to the post-fee high -> no second fee.
    rets = [0.10, 0, 0, 0, 0] + [-0.05, 1 / 0.95 - 1] + [0.0] * 5
    out = apply_fees(_periods(rets, [0.0] * len(rets), start="2021-02-01"), f)
    june21 = out[out["start"] == pd.Timestamp("2021-06-01")]
    assert np.isclose(june21["perf_fee"].iloc[0], 0.205 * 0.10)
    assert out["perf_fee"].iloc[5:].max() < 1e-9


def test_management_fee_accrues_monthly():
    out = apply_fees(_periods([0.0] * 12, [0.0] * 12), F.model_copy(update={"perf_fee": 0.0}))
    assert np.isclose(np.prod(1 + out["net_ret"]) - 1, -0.0154, atol=2e-4)


def test_smoothed_ranks_average_three_months_of_percentiles_and_drop_unscored_names():
    dates = pd.date_range("2021-01-01", periods=3, freq="MS")
    s = pd.Series(
        [3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 3.0, np.nan],
        index=pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "symbol"]),
    )
    r = smoothed_ranks(s, 3)
    assert np.isnan(r.loc[dates[2], "C"])  # not scored this month: no rank
    # B scored best this month, but A led the two months before: A ranks first
    assert r.loc[dates[2], "A"] == 1 and r.loc[dates[2], "B"] == 2


def _market(n_names=30, months=6, crash: str | None = None) -> Market:
    reviews = pd.date_range("2021-01-01", periods=months, freq="MS")
    execs = reviews + pd.Timedelta(days=1)
    syms = names(n_names)
    ranks = pd.DataFrame([list(range(1, n_names + 1))] * months, index=reviews, columns=syms)
    ret = pd.DataFrame(0.01, index=execs, columns=syms)
    px = pd.DataFrame(1.0, index=reviews, columns=syms).cumprod()
    if crash:
        px.loc[reviews[2] :, crash] = 0.6  # -40% from cost by the third review
        ranks.loc[reviews[2] :, crash] = 40  # model has cooled on it (rank 40: hold, but > 30)
    full = pd.DataFrame(True, index=reviews, columns=syms)
    return Market(
        reviews=reviews,
        execs=execs,
        ranks=ranks,
        period_ret=ret,
        review_px=px,
        exec_px=pd.DataFrame(1.0, index=execs, columns=syms),
        alive=full,
        adv=pd.DataFrame(1e8, index=reviews, columns=syms),
        vol=pd.DataFrame(0.02, index=reviews, columns=syms),
        half_spread_bps=pd.DataFrame(10.0, index=reviews, columns=syms),
        sector=pd.DataFrame(
            [[f"sec{i % 10}" for i in range(n_names)]] * months, index=reviews, columns=syms
        ),
        explorer=pd.DataFrame(False, index=reviews, columns=syms),
        bench_ret=pd.Series(0.0, index=execs),
        bench_review_ret=pd.Series(0.0, index=reviews),
        cash_rate=pd.Series(0.04, index=execs),
    )


def test_the_fund_holds_the_top_twenty_and_ten_percent_cash():
    res = simulate(_market(), F, tiered=False)
    first = res.holdings[res.holdings["date"] == res.holdings["date"].min()]
    assert len(first) == 20 and np.isclose(first["weight"].sum(), 0.90)
    assert len(res.periods) == 5 and not res.live_book.empty


def test_a_name_between_ranks_20_and_50_is_kept():
    m = _market()
    m.ranks.loc[m.reviews[1] :, "S00"] = 35  # slipped out of the top 20, still inside 50
    res = simulate(m, F, tiered=False)
    assert "S00" in set(res.live_book["symbol"])


def test_the_stop_trigger_sells_a_fallen_name_the_model_no_longer_rates():
    res = simulate(_market(crash="S03"), F, tiered=False)
    assert len(res.triggers) and bool(res.triggers.iloc[0]["sold"])
    assert "S03" not in set(res.live_book["symbol"])


def test_best_ideas_compares_top_five_with_ranks_six_to_twenty():
    m = _market(months=8)
    m.period_ret.loc[:, names(5)] = 0.03  # top 5 earn 2 points more each month
    out = best_ideas(m)
    assert out["months"] == 7 and np.isclose(out["mean_monthly_diff"], 0.02)


def test_turnover_reasons_and_cost_parts_add_up():
    res = simulate(_market(crash="S03"), F, tiered=False)
    p = res.periods
    reasons = p[[f"turnover_{k}" for k in TURNOVER_REASONS]].sum(axis=1)
    assert np.allclose(reasons, p["turnover"])
    assert np.allclose(p[list(COST_PARTS)].sum(axis=1), p["cost"])
    assert np.isclose(p["turnover_entry"].iloc[0], 0.90)  # month one: everything is an entry
    assert p["turnover_exit_stop"].sum() > 0  # S03's stop-loss sale is tagged as one


@pytest.mark.parametrize("weighting", ["equal", "tiered"])
def test_weights_respect_the_purchase_and_drift_limits(weighting):
    res = simulate(_market(), F, tiered=weighting == "tiered")
    first = res.holdings[res.holdings["date"] == res.holdings["date"].min()]
    assert first["weight"].max() <= F.max_weight_at_buy + 1e-9  # at purchase
    assert res.holdings["weight"].max() <= F.max_weight_drift + 1e-9  # after drift


def _store(after_2020: str, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Prices, eligibility and scores for 30 names, 2018-2022. Identical before 2021;
    ``after_2020`` = "resumes" or "dies" for S00 (halted from 2020-11-16), and "dies" also
    scrambles everyone's later prices."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", "2022-12-30")
    syms = names(30)
    adj = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0, 0.02, (len(days), len(syms))), axis=0)), days, syms
    )
    later = days >= "2021-01-01"
    halted = (days >= "2020-11-16") & (days < "2021-03-01")
    adj.loc[halted, "S00"] = np.nan
    if after_2020 == "dies":
        adj.loc[later, "S00"] = np.nan
        adj.loc[later] *= rng.uniform(0.2, 5.0, len(syms))
    px = adj.stack().rename("adj_close").rename_axis(["date", "symbol"]).reset_index()  # noqa: PD013
    px = px.assign(close=px["adj_close"], high=px["adj_close"] * 1.01, low=px["adj_close"] * 0.99)
    reviews = pd.date_range("2018-01-01", "2022-12-01", freq="BMS")
    elig = pd.DataFrame(
        [
            {
                "date": d,
                "symbol": s_,
                "adv_median": 1e8,
                "sector": f"sec{i % 5}",
                "is_pre_revenue": False,
                "mcap": 1e9,
                "mcap_rank": 101 + i,
            }
            for d in reviews
            for i, s_ in enumerate(syms)
        ]
    )
    idx = pd.MultiIndex.from_product([reviews, syms], names=["date", "symbol"])
    scores = pd.Series(np.random.default_rng(1).normal(size=len(idx)), idx, name="score")
    return px, elig, scores


def test_decisions_before_2021_cannot_see_2021_onwards(tmp_settings, monkeypatch):
    s = tmp_settings
    s.splits.train_start, s.splits.train_end = "2018-01-01", "2020-12-31"
    s.splits.test_start, s.splits.test_end = "2021-01-01", "2022-12-31"
    s.label.delisting_return = -0.30
    built = {}
    for case in ("resumes", "dies"):
        px, elig, scores = _store(case)
        monkeypatch.setattr("csfm.data.store.load_prices", lambda _s, px=px: px.copy())
        monkeypatch.setattr("csfm.data.asx.universe.load_eligibility", lambda _s, e=elig: e.copy())
        built[case] = pre_test_market(s, scores)
    a, b = built["resumes"], built["dies"]
    assert a is not None and b is not None
    assert a.execs.max() < pd.Timestamp("2021-01-01")
    pd.testing.assert_frame_equal(a.period_ret, b.period_ret)
    pd.testing.assert_series_equal(a.bench_ret, b.bench_ret)
    assert choose_weighting(a, F) == choose_weighting(b, F)
    # LightGBM: scores only from the test period on, so no test and equal weights
    assert pre_test_market(s, scores[scores.index.get_level_values("date") >= "2021-01-01"]) is None
    tiered, bi = choose_weighting(None, F)
    assert not tiered and bi["months"] == 0
