"""Fund simulator for the pre-registered rules in ``docs/fund_rules.md``.

Monthly: decide on the review day's close from smoothed model ranks, trade at the next
trading day's close, hold to the next execution. Weights drift with prices; a holding is
traded only when it enters, exits, drifts past the band or breaks a limit. Costs, cash
interest, management and performance fees (high-water mark) are applied, and every month
is compared with the self-built Small Ordinaries proxy.

The pure pieces (:func:`target_weights`, :func:`apply_limits`, :func:`apply_drift_policy`,
:func:`trade_cost`, :func:`apply_fees`, :func:`best_ideas`) are what the tests pin down;
:func:`simulate` wires them together over a :class:`Market`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from ..config import FundCfg, Settings
from ..logging_setup import get_logger
from .fund_execution import execute_weight_orders

log = get_logger(__name__)

STALE_DAYS = 30  # no price for this long before a review: the holding is gone (delisted)


def _num(x: object) -> float:
    """A pandas scalar as a float (pandas' type stubs type cell lookups very loosely)."""
    return float(cast(Any, x))


def _row(frame: pd.DataFrame, key: object) -> pd.Series:
    return cast(pd.Series, frame.loc[cast(Any, key)])


# ---------------------------------------------------------------------------
# weights and limits
# ---------------------------------------------------------------------------


def target_weights(ordered: list[str], f: FundCfg, tiered: bool) -> pd.Series:
    """Invested target weights (summing to ``1 - cash_target``) for holdings best-rank first."""
    n = len(ordered)
    if n == 0:
        return pd.Series(dtype=float)
    invested = 1.0 - f.cash_target
    if not tiered:
        return pd.Series(invested / n, index=ordered)
    w: list[float] = []
    for size, weight in zip(f.tier_sizes, f.tier_weights, strict=True):
        w += [weight] * size
    w = w[:n]
    rest = n - len(w)
    if rest:
        w += [max(0.0, invested - sum(w)) / rest] * rest
    out = pd.Series(w, index=ordered)
    return out * (invested / out.sum())


def apply_limits(
    target: pd.Series,
    cap: pd.Series,
    sector: pd.Series,
    explorer: pd.Series,
    f: FundCfg,
) -> pd.Series:
    """Clip targets to position, sector and explorer limits; spill the shortfall.

    The shortfall first goes to cash, up to ``cash_max``; anything beyond is shared pro
    rata across holdings that still have room under every limit.
    """
    t = target.clip(upper=cap.reindex(target.index).fillna(0.0)).astype(float)
    t = _scale_groups(t, sector.reindex(t.index).fillna("Unknown"), f.sector_cap)
    t = _scale_flag(t, explorer.reindex(t.index).fillna(False).astype(bool), f.explorer_max_total)
    invested_min = 1.0 - f.cash_max
    for _ in range(20):
        spill = invested_min - float(t.sum())
        if spill <= 1e-9:
            break
        room = _room(t, cap, sector, explorer, f)
        if room.sum() <= 1e-12:
            break
        t = t + room * min(1.0, spill / float(room.sum()))
    return t


def _scale_groups(t: pd.Series, groups: pd.Series, limit: float) -> pd.Series:
    t = t.copy()
    for _, idx in t.groupby(groups).groups.items():
        total = float(t[idx].sum())
        if total > limit:
            t[idx] *= limit / total
    return t


def _scale_flag(t: pd.Series, flag: pd.Series, limit: float) -> pd.Series:
    t = t.copy()
    total = float(t[flag].sum())
    if total > limit:
        t[flag] *= limit / total
    return t


def _room(t: pd.Series, cap: pd.Series, sector: pd.Series, explorer: pd.Series, f: FundCfg):
    sec = sector.reindex(t.index).fillna("Unknown")
    exp = explorer.reindex(t.index).fillna(False).astype(bool)
    room = (cap.reindex(t.index).fillna(0.0) - t).clip(lower=0.0)
    sec_left = (f.sector_cap - t.groupby(sec).transform("sum")).clip(lower=0.0)
    room = pd.Series(np.minimum(room.to_numpy(), sec_left.to_numpy()), index=room.index)
    exp_left = max(0.0, f.explorer_max_total - float(t[exp].sum()))
    room[exp] = np.minimum(room[exp], exp_left)
    return room


def apply_drift_policy(
    current: pd.Series, target: pd.Series, sector: pd.Series, explorer: pd.Series, f: FundCfg
) -> pd.Series:
    """New weights: keep a continuing holding's drifted weight unless a rule forces a trade."""
    new = target.copy()
    for sym, tw in target.items():
        cw = float(current.get(sym, 0.0))
        if cw > 0 and abs(cw - tw) <= f.drift_band and cw <= f.max_weight_drift:
            new[str(sym)] = cw
    sec = sector.reindex(new.index).fillna("Unknown")
    for s_name, total in new.groupby(sec).sum().items():
        if total > f.sector_cap + 1e-12:
            idx = sec[sec == s_name].index
            new[idx] = target[idx]
    exp = explorer.reindex(new.index).fillna(False).astype(bool)
    if float(new[exp].sum()) > f.explorer_max_total + 1e-12:
        new[exp] = target[exp]
    cash = 1.0 - float(new.sum())
    if cash < f.cash_min - 1e-12 or cash > f.cash_max + 1e-12:
        new = target.copy()
    return new


def liquidity_cap(adv: pd.Series, f: FundCfg) -> pd.Series:
    """Largest weight sellable in ``liquidity_days`` at ``liquidity_participation`` of ADV."""
    return (adv.fillna(0.0) * f.liquidity_participation * f.liquidity_days / f.nav).clip(lower=0.0)


# ---------------------------------------------------------------------------
# costs and fees
# ---------------------------------------------------------------------------


COST_PARTS = ("cost_brokerage", "cost_spread", "cost_impact")
TURNOVER_REASONS = ("entry", "exit_rank", "exit_stop", "exit_ineligible", "exit_cut", "resize")


def trade_cost_parts(
    delta: pd.Series, adv: pd.Series, vol: pd.Series, half_spread_bps: pd.Series, f: FundCfg
) -> dict[str, float]:
    """Cost (fraction of NAV) of trading ``|delta|``: brokerage + half spread + sqrt impact.

    ``cost`` is the total; ``COST_PARTS`` split it. A trade is split over as many days as
    needed (up to ``liquidity_days``) to stay at or under ``liquidity_participation`` of
    daily value traded.
    """
    d = delta.abs()
    d = d[d > 0]
    if d.empty:
        return dict.fromkeys(("cost", *COST_PARTS), 0.0)
    value = d * f.nav
    a = adv.reindex(d.index).astype(float)
    a = a.where(a > 0)
    days = np.ceil(value / (f.liquidity_participation * a)).clip(1, f.liquidity_days).fillna(1)
    participation = (value / (days * a)).fillna(1.0)
    impact = f.impact_vol_mult * vol.reindex(d.index).fillna(0.05) * np.sqrt(participation)
    spread = half_spread_bps.reindex(d.index).fillna(0.0).clip(lower=f.min_half_spread_bps)
    per_unit = f.brokerage_bps / 1e4 + spread / 1e4 + impact
    k = f.cost_multiplier
    return {
        "cost": float((d * per_unit).sum() * k),  # the total exactly as before the split
        "cost_brokerage": float(d.sum() * f.brokerage_bps / 1e4 * k),
        "cost_spread": float((d * spread).sum() / 1e4 * k),
        "cost_impact": float((d * impact).sum() * k),
    }


def trade_cost(
    delta: pd.Series, adv: pd.Series, vol: pd.Series, half_spread_bps: pd.Series, f: FundCfg
) -> float:
    return trade_cost_parts(delta, adv, vol, half_spread_bps, f)["cost"]


def select_cost_aware_book(
    keep: list[str],
    ranks: pd.Series,
    current: pd.Series,
    expected_return: pd.Series | None,
    adv: pd.Series,
    vol: pd.Series,
    half_spread_bps: pd.Series,
    f: FundCfg,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Select entrants and optional replacements after estimating their trading costs.

    Forced exits have already been removed from ``keep``.  A continuing holding is only
    replaced when its forecast disadvantage is greater than 1.25 times the estimated
    sell-and-buy cost (configurable through ``replacement_cost_hurdle``).
    """
    keep = sorted(set(keep), key=lambda symbol: float(ranks.get(symbol, np.inf)))
    candidates = [
        str(symbol)
        for symbol in ranks.sort_values().index
        if ranks[symbol] <= f.buy_rank and str(symbol) not in keep
    ]
    decisions: list[dict[str, Any]] = []
    if not f.cost_aware_selection or expected_return is None:
        book = sorted(set(keep) | set(candidates), key=lambda symbol: float(ranks[symbol]))
        return book[: f.max_names], decisions

    expected = expected_return.reindex(ranks.index).astype(float)
    position_weight = (1.0 - f.cash_target) / max(f.min_names, len(keep), 1)

    def one_way_cost(symbol: str, weight: float) -> float:
        return trade_cost_parts(pd.Series({symbol: weight}), adv, vol, half_spread_bps, f)["cost"]

    def entry_utility(symbol: str) -> float:
        alpha = float(expected.get(symbol, np.nan))
        return (
            -np.inf
            if not np.isfinite(alpha)
            else position_weight * alpha - one_way_cost(symbol, position_weight)
        )

    # When there are genuine vacancies, forecast return net of entry cost decides which
    # top-20 names enter first.  Rank breaks ties deterministically.
    candidates.sort(key=lambda symbol: (-entry_utility(symbol), float(ranks[symbol])))
    book = keep.copy()
    while candidates and len(book) < f.max_names:
        candidate = candidates.pop(0)
        book.append(candidate)
        decisions.append(
            {
                "candidate": candidate,
                "incumbent": None,
                "decision": "enter_vacancy",
                "expected_benefit": float(position_weight * expected.get(candidate, np.nan)),
                "estimated_cost": one_way_cost(candidate, position_weight),
                "required_benefit": one_way_cost(candidate, position_weight),
            }
        )

    # A full book is different: compare the best remaining candidate with the weakest
    # continuing holding and include both sides of the trade in the hurdle.
    for candidate in candidates:
        continuing = [symbol for symbol in book if symbol in current.index and current[symbol] > 0]
        if not continuing:
            break
        incumbent = min(
            continuing,
            key=lambda symbol: (
                float(expected.get(symbol, -np.inf)),
                -float(ranks.get(symbol, np.inf)),
            ),
        )
        candidate_alpha = float(expected.get(candidate, np.nan))
        incumbent_alpha = float(expected.get(incumbent, np.nan))
        if not np.isfinite(candidate_alpha) or not np.isfinite(incumbent_alpha):
            continue
        sell_weight = float(current.get(incumbent, position_weight))
        estimated_cost = one_way_cost(incumbent, -sell_weight) + one_way_cost(
            candidate, sell_weight
        )
        benefit = sell_weight * (candidate_alpha - incumbent_alpha)
        required = f.replacement_cost_hurdle * estimated_cost
        accepted = benefit > required
        decisions.append(
            {
                "candidate": candidate,
                "incumbent": incumbent,
                "decision": "replace" if accepted else "reject_replacement",
                "expected_benefit": benefit,
                "estimated_cost": estimated_cost,
                "required_benefit": required,
            }
        )
        if accepted:
            book.remove(incumbent)
            book.append(candidate)
    return sorted(book, key=lambda symbol: float(ranks[symbol])), decisions


def apply_fees(periods: pd.DataFrame, f: FundCfg) -> pd.DataFrame:
    """Add ``net_ret``: management fee accrued per period, performance fee settled each
    30 June (and at the last period) on outperformance above a relative high-water mark.

    ``periods`` needs ``start``, ``end``, ``ret`` (after costs) and ``bench``.
    """
    out = periods.copy()
    fund_lvl, bench_lvl, hwm = 1.0, 1.0, 1.0
    net, perf = [], []
    starts = [pd.Timestamp(x) for x in out["start"].tolist()]
    ends = [pd.Timestamp(x) for x in out["end"].tolist()]
    rets, benches = out["ret"].tolist(), out["bench"].tolist()
    for i in range(len(out)):
        dt = (ends[i] - starts[i]).days / 365.25
        before = fund_lvl
        fund_lvl *= (1.0 + rets[i]) * (1.0 - f.mgmt_fee * dt)
        bench_lvl *= 1.0 + (benches[i] if pd.notna(benches[i]) else 0.0)
        fee = 0.0
        last = i == len(out) - 1
        # a period belongs to the financial year it starts in (June's ends in early July)
        if last or _fy(starts[i + 1]) != _fy(starts[i]):
            rel = fund_lvl / bench_lvl
            if rel > hwm:
                fee = f.perf_fee * (rel / hwm - 1.0)
                fund_lvl *= 1.0 - fee
            hwm = max(hwm, fund_lvl / bench_lvl)
        net.append(fund_lvl / before - 1.0)
        perf.append(fee)
    out["net_ret"] = net
    out["perf_fee"] = perf
    return out


def _fy(d: pd.Timestamp) -> int:
    return d.year + (1 if d.month >= 7 else 0)


# ---------------------------------------------------------------------------
# market inputs
# ---------------------------------------------------------------------------


@dataclass
class Market:
    """Everything the simulator reads, aligned on review dates."""

    reviews: pd.DatetimeIndex
    execs: pd.DatetimeIndex  # next trading day after each review (the last data day at the end)
    ranks: pd.DataFrame  # review x symbol, 1 = best; NaN = not scored (not eligible)
    period_ret: pd.DataFrame  # exec_i x symbol: simple return exec_i -> exec_{i+1}
    review_px: pd.DataFrame  # review x symbol: adjusted price (ffilled) for stop checks
    exec_px: pd.DataFrame  # exec x symbol: adjusted price at execution (cost basis)
    alive: pd.DataFrame  # review x symbol: traded within STALE_DAYS
    adv: pd.DataFrame  # review x symbol: A$ median daily value traded
    vol: pd.DataFrame  # review x symbol: daily volatility (60d)
    half_spread_bps: pd.DataFrame  # review x symbol
    sector: pd.DataFrame  # review x symbol
    explorer: pd.DataFrame  # review x symbol (bool)
    bench_ret: pd.Series  # exec_i -> exec_{i+1}
    bench_review_ret: pd.Series  # review_i -> review_{i+1} (for the stop trigger)
    cash_rate: pd.Series  # annual decimal, at exec dates
    expected_return: pd.DataFrame | None = None  # frozen, pre-test 12-month alpha calibration
    daily_price: pd.DataFrame | None = None  # adjusted close, every ASX session
    daily_value: pd.DataFrame | None = None  # raw close * volume, every ASX session
    delisting_events: list[Any] = field(default_factory=list)
    extras: dict = field(default_factory=dict)


def smoothed_ranks(scores: pd.Series, months: int) -> pd.DataFrame:
    """Rank on the mean of the last ``months`` cross-sectional percentile scores.

    Percentiles first, because each yearly refit has its own score scale. A name not
    scored this month (not eligible) gets no rank, whatever its history.
    """
    wide = scores.unstack("symbol").sort_index()  # noqa: PD010
    pct = wide.rank(axis=1, pct=True)
    smooth = pct.rolling(months, min_periods=1).mean().where(wide.notna())
    return smooth.rank(axis=1, ascending=False, method="first")


def calibration_returns(
    prices: pd.DataFrame, s: Settings, unknown_delisting_return: float | None = None
) -> pd.Series:
    """12-month forward log returns with terminal payouts, the target of the calibration."""
    from ..data.asx.delistings import terminal_returns
    from ..ml.labels import compute_forward_returns

    terminal, _ = terminal_returns(prices, s, unknown_return=unknown_delisting_return)
    return compute_forward_returns(
        prices,
        horizon=s.label.forward_horizon_days,
        delisting_return=None,
        delisting_returns=terminal,
    )["fwd_ret"]


def calibrate_expected_returns(
    scores: pd.Series,
    prices: pd.DataFrame,
    s: Settings,
    unknown_delisting_return: float | None = None,
    realised: pd.Series | None = None,
) -> tuple[pd.DataFrame | None, dict[str, float]]:
    """Map score percentiles to 12-month excess returns using pre-test data only.

    ``realised`` (forward returns from :func:`calibration_returns`) skips recomputing them.
    """
    score_pct = scores.unstack("symbol").sort_index().rank(axis=1, pct=True)  # noqa: PD010
    if realised is None:
        realised = calibration_returns(prices, s, unknown_delisting_return)
    calibration_end = min(
        pd.Timestamp(s.models.composite.select_end),
        pd.Timestamp(s.splits.train_end),
    )
    x = cast(pd.Series, (score_pct - 0.5).stack()).rename("x")  # noqa: PD013
    joined = pd.concat([x, realised.rename("y")], axis=1).dropna()
    joined = joined[joined.index.get_level_values("date") <= calibration_end]
    joined["y"] = joined["y"] - joined.groupby(level="date")["y"].transform("mean")
    months = joined.index.get_level_values("date").nunique()
    if months < s.fund.alpha_calibration_min_months or float((joined["x"] ** 2).sum()) == 0:
        return None, {"months": float(months), "slope": float("nan")}
    slope = max(0.0, float((joined["x"] * joined["y"]).sum() / (joined["x"] ** 2).sum()))
    expected = (score_pct - 0.5) * slope
    return expected, {"months": float(months), "slope": slope}


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------


@dataclass
class SimResult:
    periods: pd.DataFrame  # one row per holding period
    holdings: pd.DataFrame  # (review, symbol) -> post-trade weight, rank, sector ...
    triggers: pd.DataFrame  # stop-loss review triggers
    live_book: pd.DataFrame  # decided at the last review, to trade next day
    orders: pd.DataFrame = field(default_factory=pd.DataFrame)
    fills: pd.DataFrame = field(default_factory=pd.DataFrame)
    decisions: pd.DataFrame = field(default_factory=pd.DataFrame)


def simulate(m: Market, f: FundCfg, tiered: bool) -> SimResult:
    w = pd.Series(dtype=float)  # pre-trade weights at the current execution
    basis: dict[str, float] = {}  # average cost (adjusted price) per holding
    rows, snaps, trig, order_rows, fill_rows, decision_rows = [], [], [], [], [], []
    live = pd.DataFrame()
    n = len(m.reviews)
    for i, d in enumerate(m.reviews):
        e = m.execs[i]
        ranks = _row(m.ranks, d).dropna().astype(float)
        sector = _row(m.sector, d)
        explorer = _row(m.explorer, d).fillna(False).astype(bool)

        # holdings that stopped trading are gone; their value (incl. delisting) is cash
        alive = _row(m.alive, d).reindex(w.index).fillna(False).astype(bool).to_numpy()
        for sym in w.index[~alive]:
            basis.pop(str(sym), None)
        w = w[alive]

        held = list(w.index)
        keep = [h for h in held if ranks.get(h, np.inf) <= f.sell_rank]
        stop_sold: set[str] = set()
        # stop-loss review trigger
        for h in list(keep):
            px, b = _num(m.review_px.loc[d, h]), basis.get(h)
            from_cost = px / b - 1.0 if b and not math.isnan(px) else math.nan
            rel3 = _rel_3m(m, i, h)
            if (pd.notna(from_cost) and from_cost <= f.stop_from_cost) or (
                pd.notna(rel3) and rel3 <= f.stop_vs_bench_3m
            ):
                sold = ranks.get(h, np.inf) > f.stop_keep_rank
                trig.append(
                    {
                        "date": d,
                        "symbol": h,
                        "from_cost": from_cost,
                        "rel_3m": rel3,
                        "rank": ranks.get(h, np.nan),
                        "sold": sold,
                    }
                )
                if sold:
                    keep.remove(h)
                    stop_sold.add(h)

        expected = None
        if m.expected_return is not None and d in m.expected_return.index:
            expected = _row(m.expected_return, d)
        book, decisions = select_cost_aware_book(
            keep,
            ranks,
            w,
            expected,
            _row(m.adv, d),
            _row(m.vol, d),
            _row(m.half_spread_bps, d),
            f,
        )
        for decision in decisions:
            decision_rows.append({"review": d, **decision})
        if len(book) < f.min_names:
            extra = [str(s_) for s_ in ranks.sort_values().index if s_ not in book]
            book += extra[: f.min_names - len(book)]
            book = sorted(book, key=lambda x: ranks[x])

        cap = pd.Series(f.max_weight_at_buy, index=book)
        cap[explorer.reindex(book).fillna(False).to_numpy()] = f.explorer_max_weight
        liq = liquidity_cap(_row(m.adv, d).reindex(book), f)
        cap = pd.concat([cap, liq], axis=1).min(axis=1)
        target = apply_limits(target_weights(book, f, tiered), cap, sector, explorer, f)
        new = apply_drift_policy(w.reindex(book).fillna(0.0), target, sector, explorer, f)
        new = new[new > 0]

        delta = new.reindex(new.index.union(w.index)).fillna(0.0) - w.reindex(
            new.index.union(w.index)
        ).fillna(0.0)

        end = (
            m.execs[i + 1]
            if i < n - 1
            else (
                pd.Timestamp(m.daily_price.index.max()) + pd.Timedelta(days=1)
                if m.daily_price is not None and len(m.daily_price.index)
                else e + pd.Timedelta(days=1)
            )
        )
        execution = None
        if m.daily_price is not None and m.daily_value is not None:
            execution = execute_weight_orders(
                delta,
                e,
                end,
                m.daily_price,
                m.daily_value,
                _row(m.half_spread_bps, d),
                _row(m.vol, d),
                f,
            )
            actual_delta = execution.actual_delta.reindex(delta.index).fillna(0.0)
            actual_new = w.reindex(delta.index).fillna(0.0) + actual_delta
            actual_new = actual_new[actual_new > 1e-12]
            parts_all = execution.cost_parts.copy()
            if not execution.orders.empty:
                order_rows.extend(
                    execution.orders.assign(review=d, execution_start=e).to_dict("records")
                )
            if not execution.fills.empty:
                fill_rows.extend(execution.fills.assign(review=d).to_dict("records"))
        else:
            actual_delta = delta
            actual_new = new
            parts_all = trade_cost_parts(
                actual_delta,
                _row(m.adv, d),
                _row(m.vol, d),
                _row(m.half_spread_bps, d),
                f,
            )
        cost = float(parts_all["cost"])
        parts = {key: float(parts_all[key]) for key in COST_PARTS}
        why = dict.fromkeys(TURNOVER_REASONS, 0.0)
        for key, dw in actual_delta.items():
            sym = str(key)
            if abs(dw) <= 1e-12:
                continue
            if float(w.get(sym, 0.0)) <= 0:
                why["entry"] += dw
            elif actual_new.get(sym, 0.0) > 0:
                why["resize"] += abs(dw)
            elif sym in stop_sold:
                why["exit_stop"] += -dw
            elif sym not in ranks.index:
                why["exit_ineligible"] += -dw
            elif ranks[sym] > f.sell_rank:
                why["exit_rank"] += -dw
            else:  # cut to the 25-name cap, or a limit left it no weight
                why["exit_cut"] += -dw

        # Update average cost from the prices at which buys really filled.  The legacy
        # synthetic-test path has one immediate fill at the execution close.
        buys_for_basis: list[tuple[str, float, float]] = []
        if execution is not None and not execution.fills.empty:
            for fill in execution.fills.itertuples(index=False):
                if _num(fill.fill_weight) > 0:
                    buys_for_basis.append(
                        (str(fill.symbol), _num(fill.fill_weight), _num(fill.price))
                    )
        else:
            for sym, dw in actual_delta[actual_delta > 0].items():
                p = _num(m.exec_px.loc[e, sym]) if sym in m.exec_px.columns else math.nan
                buys_for_basis.append((str(sym), float(dw), p))
        bought_so_far: dict[str, float] = {}
        for sym, bought, price in buys_for_basis:
            if not np.isfinite(price) or price <= 0:
                continue
            old = float(w.get(sym, 0.0)) + bought_so_far.get(sym, 0.0)
            basis[sym] = (
                price
                if old <= 0 or sym not in basis
                else ((old + bought) / (old / basis[sym] + bought / price))
            )
            bought_so_far[sym] = bought_so_far.get(sym, 0.0) + bought
        for sym in list(basis):
            if actual_new.get(sym, 0.0) <= 0:
                basis.pop(sym, None)

        snap = pd.DataFrame(
            {
                "date": d,
                "symbol": actual_new.index,
                "weight": actual_new.to_numpy(),
                "rank": ranks.reindex(actual_new.index).to_numpy(),
                "sector": sector.reindex(actual_new.index).to_numpy(),
                "explorer": explorer.reindex(actual_new.index).to_numpy(),
            }
        )
        snaps.append(snap)
        cash = 1.0 - float(actual_new.sum())
        if i == n - 1:
            live = snap
            break

        start = e
        rc = float(m.cash_rate.get(e, 0.0)) * (end - start).days / 365.25
        if execution is None:
            r = _row(m.period_ret, e).reindex(actual_new.index).fillna(0.0)
            values = actual_new * (1.0 + r)
            cash_val = (cash - cost) * (1.0 + rc)
        else:
            start_px = _row(m.exec_px, e).reindex(actual_new.index).astype(float)
            shares = w.reindex(actual_new.index).fillna(0.0) / start_px
            shares = shares.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            for fill in execution.fills.itertuples(index=False):
                shares.loc[str(fill.symbol)] = shares.get(str(fill.symbol), 0.0) + _num(
                    fill.fill_weight
                ) / _num(fill.price)
            # The period-return endpoint contains the sourced delisting settlement where
            # applicable; for ordinary names it is exactly the next execution price.
            r = _row(m.period_ret, e).reindex(actual_new.index)
            end_px = start_px * (1.0 + r)
            daily = cast(pd.DataFrame, m.daily_price)  # always set when execution ran
            fallback_end = daily.loc[daily.index < end].ffill().iloc[-1]
            end_px = end_px.where(end_px.notna(), fallback_end.reindex(actual_new.index))
            values = shares * end_px.fillna(start_px)

            annual_rate = float(m.cash_rate.get(e, 0.0))
            cash_val = (1.0 - float(w.sum())) * (1.0 + annual_rate * (end - start).days / 365.25)
            if not execution.fills.empty:
                for fill in execution.fills.itertuples(index=False):
                    remaining_days = max(0, (end - pd.Timestamp(cast(Any, fill.date))).days)
                    cash_flow = -_num(fill.fill_weight) - _num(fill.cost)
                    cash_val += cash_flow * (1.0 + annual_rate * remaining_days / 365.25)
        total = _num(values.sum()) + cash_val
        rows.append(
            {
                "review": d,
                "start": start,
                "end": end,
                "ret": total - 1.0,
                "cost": cost,
                **parts,
                "turnover": float(actual_delta.abs().sum()),
                "requested_turnover": float(delta.abs().sum()),
                "unfilled_turnover": float((delta - actual_delta).abs().sum()),
                **{f"turnover_{k}": v for k, v in why.items()},
                "n_names": len(actual_new),
                "cash": cash,
                "top5": float(actual_new.nlargest(5).sum()),
                "eff_n": (
                    float(1.0 / ((actual_new / actual_new.sum()) ** 2).sum())
                    if len(actual_new)
                    else 0.0
                ),
                "bench": float(m.bench_ret.get(e, np.nan)),
            }
        )
        w = values / total

    periods = pd.DataFrame(rows)
    holdings = pd.concat(snaps, ignore_index=True) if snaps else pd.DataFrame()
    return SimResult(
        periods,
        holdings,
        pd.DataFrame(trig),
        live,
        pd.DataFrame(order_rows),
        pd.DataFrame(fill_rows),
        pd.DataFrame(decision_rows),
    )


def _rel_3m(m: Market, i: int, sym: str) -> float:
    """Stock minus benchmark return over the last 3 review periods (review prices only)."""
    if i < 3:
        return float("nan")
    d0, d1 = m.reviews[i - 3], m.reviews[i]
    p0, p1 = _num(m.review_px.loc[d0, sym]), _num(m.review_px.loc[d1, sym])
    if math.isnan(p0) or math.isnan(p1) or p0 <= 0:
        return float("nan")
    b = m.bench_review_ret.loc[d0 : m.reviews[i - 1]].fillna(0.0).to_numpy(dtype=float)
    return (p1 / p0 - 1.0) - (float(np.prod(1.0 + b)) - 1.0)


# ---------------------------------------------------------------------------
# best ideas and summary
# ---------------------------------------------------------------------------


def best_ideas(m: Market, top: int = 5, upto: int = 20) -> dict:
    """Monthly return of the model's top ``top`` minus its ranks ``top+1..upto``."""
    diffs = []
    for i, d in enumerate(m.reviews[:-1]):
        r = _row(m.period_ret, m.execs[i])
        rk = _row(m.ranks, d).astype(float)
        a = r.reindex(rk.index[(rk <= top).to_numpy()]).dropna()
        b = r.reindex(rk.index[((rk > top) & (rk <= upto)).to_numpy()]).dropna()
        if len(a) and len(b):
            diffs.append(_num(a.mean()) - _num(b.mean()))
    x = np.array(diffs)
    t = float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 else float("nan")
    return {
        "months": len(x),
        "mean_monthly_diff": float(x.mean()) if len(x) else float("nan"),
        "t_stat": t,
    }


def summarise(periods: pd.DataFrame, f: FundCfg) -> dict:
    """Headline numbers and the pre-registered pass/fail test."""
    p = apply_fees(periods, f)
    years = (p["end"].iloc[-1] - p["start"].iloc[0]).days / 365.25
    ppy = len(p) / years

    def cagr(r: pd.Series) -> float:
        return float(np.prod(1.0 + r.to_numpy()) ** (1.0 / years) - 1.0)

    def max_dd(r: pd.Series) -> float:
        eq = np.cumprod(1.0 + r.to_numpy())
        return float(np.min(eq / np.maximum.accumulate(eq) - 1.0))

    def underwater(r: pd.Series) -> int:
        eq = np.cumprod(1.0 + r.to_numpy())
        peak, longest, run = -np.inf, 0, 0
        for v in eq:
            run = 0 if v >= peak else run + 1
            peak = max(peak, v)
            longest = max(longest, run)
        return longest

    net, gross, bench = p["net_ret"], p["ret"], p["bench"].fillna(0.0)
    excess = net - bench
    win = 36
    roll = (
        pd.Series(np.cumprod(1.0 + net.to_numpy()))
        .pipe(lambda eq: eq / eq.shift(win) - 1.0)
        .dropna()
    )
    roll_b = (
        pd.Series(np.cumprod(1.0 + bench.to_numpy()))
        .pipe(lambda eq: eq / eq.shift(win) - 1.0)
        .dropna()
    )
    out: dict[str, Any] = {
        "start": str(p["start"].iloc[0].date()),
        "end": str(p["end"].iloc[-1].date()),
        "months": len(p),
        "cagr_gross_of_fees": cagr(gross),
        "cagr_net_of_fees": cagr(net),
        "bench_cagr": cagr(bench),
        "excess_cagr_net": cagr(net) - cagr(bench),
        "excess_t_stat": float(excess.mean() / (excess.std(ddof=1) / math.sqrt(len(excess)))),
        "ann_vol_net": float(net.std(ddof=1) * math.sqrt(ppy)),
        "tracking_error": float(excess.std(ddof=1) * math.sqrt(ppy)),
        "max_drawdown_net": max_dd(net),
        "bench_max_drawdown": max_dd(bench),
        "longest_underwater_months": underwater(net),
        "growth_of_10k_net": float(10_000 * np.prod(1.0 + net.to_numpy())),
        "bench_growth_of_10k": float(10_000 * np.prod(1.0 + bench.to_numpy())),
        "min_rolling_3y_net": float(roll.min()) if len(roll) else float("nan"),
        "min_rolling_3y_vs_bench": float((roll - roll_b).min()) if len(roll) else float("nan"),
        "avg_monthly_turnover": float(p["turnover"].mean()),
        "avg_monthly_cost": float(p["cost"].mean()),
        "avg_names": float(p["n_names"].mean()),
        "avg_cash": float(p["cash"].mean()),
        "avg_top5": float(p["top5"].mean()),
        "total_perf_fees": float(p["perf_fee"].sum()),
        # shortcut: the cost is added back without a month's cash interest on it (~0.3% of it)
        "cagr_before_costs": cagr(gross + p["cost"]),
        "cagr_after_mgmt_fee": cagr(
            apply_fees(periods, f.model_copy(update={"perf_fee": 0.0}))["net_ret"]
        ),
        **{f"avg_monthly_turnover_{k}": float(p[f"turnover_{k}"].mean()) for k in TURNOVER_REASONS},
    }
    # The before/after-costs gap, shared by each part's share of the total cost.
    gap, total = out["cagr_before_costs"] - out["cagr_gross_of_fees"], float(p["cost"].sum())
    for k in COST_PARTS:
        out[f"{k}_a_year"] = gap * float(p[k].sum()) / total if total > 0 else 0.0
    out["pass_beats_benchmark"] = out["cagr_net_of_fees"] > out["bench_cagr"]
    out["pass_rolling_3y_positive"] = bool(len(roll) and roll.min() > 0)
    out["pass"] = out["pass_beats_benchmark"] and out["pass_rolling_3y_positive"]
    return out


def write_outputs(out_dir: Path, res: SimResult, summary: dict, f: FundCfg) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_fees(res.periods, f).to_csv(out_dir / "fund_periods.csv", index=False)
    res.holdings.to_csv(out_dir / "fund_holdings.csv", index=False)
    res.triggers.to_csv(out_dir / "fund_stop_triggers.csv", index=False)
    res.live_book.to_csv(out_dir / "fund_live_book.csv", index=False)
    res.orders.to_csv(out_dir / "fund_orders.csv", index=False)
    res.fills.to_csv(out_dir / "fund_fills.csv", index=False)
    res.decisions.to_csv(out_dir / "fund_selection_decisions.csv", index=False)
    (out_dir / "fund_summary.json").write_text(json.dumps(summary, indent=2, default=str))


# ---------------------------------------------------------------------------
# wiring: stored data -> Market -> results
# ---------------------------------------------------------------------------


def build_market(
    s: Settings,
    scores: pd.Series,
    pre_test: bool = False,
    unknown_delisting_return: float | None = None,
) -> Market:
    """Align prices, eligibility, scores, the cash rate and the benchmark on review dates.

    ``pre_test`` builds the fund on ``splits.train_start`` to ``train_end`` from prices dated
    before the test starts, for decisions made before it: a stock halted in late 2020 is
    not yet known to resume or delist in 2021.
    """
    from ..data.asx.delistings import sensitivity_frame, terminal_returns
    from ..data.asx.universe import load_eligibility
    from ..data.store import load_prices
    from ..ml.labels import holding_returns
    from .benchmark import bench_returns, bench_weights
    from .costs import corwin_schultz_spread_bps

    f = s.fund
    prices = load_prices(s)
    prices["symbol"] = prices["symbol"].astype(str)
    prices["date"] = pd.to_datetime(prices["date"])
    calibration_prices = prices
    if pre_test:
        prices = prices[prices["date"] < pd.Timestamp(s.splits.test_start)]
        calibration_prices = prices
        lo, hi = pd.Timestamp(s.splits.train_start), pd.Timestamp(s.splits.train_end)
    else:
        lo, hi = pd.Timestamp(s.splits.test_start), pd.Timestamp(s.splits.test_end)
    cal = pd.DatetimeIndex(np.sort(prices["date"].unique()))

    sd = pd.DatetimeIndex(scores.index.get_level_values("date").unique()).sort_values()
    reviews = sd[(sd >= lo) & (sd <= hi)]
    pos = np.minimum(cal.searchsorted(reviews, side="right"), len(cal) - 1)
    execs = cal[pos]  # next trading day; the last data day for a review on it

    ranks = smoothed_ranks(scores, f.score_smoothing).reindex(reviews)
    px = prices.drop_duplicates(["date", "symbol"], keep="last")
    adj = px.pivot(index="date", columns="symbol", values="adj_close").sort_index()  # noqa: PD010
    filled = adj.ffill()
    terminal, delisting_events = terminal_returns(
        prices, s, unknown_return=unknown_delisting_return
    )
    period_ret = holding_returns(prices, execs, delisting_returns=terminal).unstack("symbol")  # noqa: PD010
    review_ret = holding_returns(prices, reviews, delisting_returns=terminal).unstack("symbol")  # noqa: PD010
    realised = calibration_returns(calibration_prices, s, unknown_delisting_return)
    expected_return, calibration = calibrate_expected_returns(
        scores, calibration_prices, s, realised=realised
    )

    traded_on = pd.DataFrame(
        np.where(adj.notna().to_numpy(), adj.index.to_numpy()[:, None], np.datetime64("NaT")),
        index=adj.index,
        columns=adj.columns,
    ).ffill()
    last_trade = traded_on.reindex(reviews).to_numpy(dtype="datetime64[ns]")
    gap = np.asarray(reviews, dtype="datetime64[ns]")[:, None] - last_trade
    alive = pd.DataFrame(
        ~np.isnat(last_trade) & (gap <= np.timedelta64(STALE_DAYS, "D")),
        index=reviews,
        columns=adj.columns,
    )

    vol = cast(pd.DataFrame, np.log(filled)).diff().rolling(60, min_periods=20).std()
    vol = vol.reindex(reviews)
    high = px.pivot(index="date", columns="symbol", values="high").sort_index()  # noqa: PD010
    low = px.pivot(index="date", columns="symbol", values="low").sort_index()  # noqa: PD010
    cs_fn: Any = corwin_schultz_spread_bps  # elementwise, so it takes frames too
    cs = cast(pd.DataFrame, cs_fn(high, low, high.shift(), low.shift(), floor_bps=0.0))
    spread = cs.rolling(20, min_periods=5).mean().reindex(reviews)

    elig = load_eligibility(s)
    elig["date"] = pd.to_datetime(elig["date"])
    edates = pd.DatetimeIndex(np.sort(elig["date"].unique()))
    asof = {d: edates[int(edates.searchsorted(d, side="right")) - 1] for d in reviews}
    by_date = {pd.Timestamp(cast(Any, d)): g for d, g in elig.groupby("date")}

    def field_at(col: str) -> pd.DataFrame:
        return pd.DataFrame(
            {d: by_date[asof[d]].set_index("symbol")[col] for d in reviews}
        ).T.reindex(index=reviews)

    adv = field_at("adv_median").astype(float)
    sector = field_at("sector")
    explorer = field_at("is_pre_revenue").astype("boolean").fillna(False).astype(bool)

    w_exec = {execs[i]: bench_weights(by_date[asof[d]], s) for i, d in enumerate(reviews)}
    w_review = {d: bench_weights(by_date[asof[d]], s) for d in reviews}
    bench = bench_returns(w_exec, period_ret)
    bench_review = bench_returns(w_review, review_ret)

    rba = pd.read_csv(Path(s.project_root) / f.cash_rate_path, parse_dates=["date"])
    rate = rba.set_index("date")["cash_rate"].sort_index() / 100.0
    cash_rate = rate.reindex(rate.index.union(execs)).ffill().reindex(execs)

    daily_value = None
    if "volume" in px.columns and "close" in px.columns:
        value_rows = px.assign(value_traded=px["close"].astype(float) * px["volume"].astype(float))
        daily_value = value_rows.pivot(  # noqa: PD010
            index="date", columns="symbol", values="value_traded"
        ).sort_index()

    axso = period_ret.get(s.universe.benchmark_symbol)
    return Market(
        reviews=reviews,
        execs=execs,
        ranks=ranks,
        period_ret=period_ret,
        review_px=filled.reindex(reviews),
        exec_px=filled.reindex(execs),
        alive=alive,
        adv=adv,
        vol=vol,
        half_spread_bps=spread,
        sector=sector,
        explorer=explorer,
        bench_ret=bench,
        bench_review_ret=bench_review,
        cash_rate=cash_rate,
        expected_return=(expected_return.reindex(reviews) if expected_return is not None else None),
        daily_price=filled,
        daily_value=daily_value,
        delisting_events=delisting_events,
        extras={
            "axso_period_ret": axso,
            "alpha_calibration": calibration,
            "calibration_returns": realised,
            "delisting_sensitivity": sensitivity_frame(
                delisting_events, s.delistings.sensitivity_returns
            ),
        },
    )


def load_scores(s: Settings, run_id: str, model: str) -> pd.Series:
    from ..ml.composite import load_composite_scores
    from ..ml.lgbm_ranker import load_lgbm_scores

    load = load_composite_scores if model == "composite" else load_lgbm_scores
    scores = load(s, run_id)
    if scores.empty:
        raise RuntimeError(f"No {model} scores for run '{run_id}' -- run `csfm train {model}`.")
    return scores


def pre_test_market(s: Settings, scores: pd.Series) -> Market | None:
    """The fund before the test period, for decisions; None if the model has no scores there."""
    d = scores.index.get_level_values("date")
    lo, hi = pd.Timestamp(s.splits.train_start), pd.Timestamp(s.splits.train_end)
    return build_market(s, scores, pre_test=True) if ((d >= lo) & (d <= hi)).any() else None


def choose_weighting(pre: Market | None, f: FundCfg) -> tuple[bool, dict]:
    """Tiered weights only if configured, or if ``auto`` and the best-ideas test passes.

    ``pre`` is :func:`pre_test_market`, so the test period never decides the weighting. With
    no pre-test scores (LightGBM's walk-forward starts in the test) there is no test: equal.
    """
    nan = float("nan")
    bi = (
        best_ideas(pre)
        if pre is not None
        else {"months": 0, "mean_monthly_diff": nan, "t_stat": nan}
    )
    tiered = f.weighting == "tiered" or (
        f.weighting == "auto" and bi["t_stat"] > f.best_ideas_min_t and bi["mean_monthly_diff"] > 0
    )
    return tiered, bi


def choose_explorers(
    without: tuple[Settings, pd.Series], with_: tuple[Settings, pd.Series], f: FundCfg
) -> dict:
    """Include explorers only if the fund with them is no worse after costs and fees on the
    pre-test window (docs/fund_rules.md, "Explorers"). Each pair is a run's settings and scores.
    """
    out: dict[str, Any] = {"window": [without[0].splits.train_start, without[0].splits.train_end]}
    for key, (s_, scores) in (("without", without), ("with", with_)):
        pre = pre_test_market(s_, scores)
        if pre is None:
            raise RuntimeError("No scores before the test period: the explorer test cannot run.")
        tiered, bi = choose_weighting(pre, f)
        net = summarise(simulate(pre, f, tiered).periods, f)["cagr_net_of_fees"]
        out[key] = {"cagr_net_of_fees": net, "tiered": tiered, "best_ideas": bi}
    out["include"] = out["with"]["cagr_net_of_fees"] >= out["without"]["cagr_net_of_fees"]
    return out


def run_fund(
    s: Settings,
    run_id: str,
    cost_multiplier: float | None = None,
    tag: str = "fund",
    model: str = "composite",
) -> dict:
    """Simulate the fund rules on a run's out-of-sample scores and write outputs."""
    f = (
        s.fund
        if cost_multiplier is None
        else s.fund.model_copy(update={"cost_multiplier": cost_multiplier})
    )
    scores = load_scores(s, run_id, model)
    m = build_market(s, scores)
    tiered, bi = choose_weighting(pre_test_market(s, scores), f)
    res = simulate(m, f, tiered)
    summary = summarise(res.periods, f)
    axso = m.extras.get("axso_period_ret")
    if axso is not None:
        both = pd.concat([m.bench_ret.rename("proxy"), axso.rename("axso")], axis=1).dropna()
        yrs = len(both) / 12.0
        summary["benchmark_check"] = {
            "corr_with_axso_price_index": _num(both["proxy"].corr(both["axso"])),
            "proxy_minus_axso_per_year": float(
                np.prod(1 + both["proxy"]) ** (1 / yrs) - np.prod(1 + both["axso"]) ** (1 / yrs)
            ),
        }
    summary.update(
        {
            "run_id": run_id,
            "model": model,
            "tiered": tiered,
            "best_ideas": bi,
            "cost_multiplier": f.cost_multiplier,
            "stop_triggers": len(res.triggers),
            "stop_sales": int(res.triggers["sold"].sum()) if len(res.triggers) else 0,
            "alpha_calibration": m.extras.get("alpha_calibration", {}),
            "replacement_decisions": int(len(res.decisions)),
            "replacements_accepted": int(res.decisions["decision"].eq("replace").sum())
            if len(res.decisions)
            else 0,
            "replacements_rejected": int(res.decisions["decision"].eq("reject_replacement").sum())
            if len(res.decisions)
            else 0,
            "orders_requested_notional": float(
                res.orders.get("requested_notional", pd.Series(dtype=float)).sum()
            ),
            "orders_filled_notional": float(
                res.orders.get("filled_notional", pd.Series(dtype=float)).sum()
            ),
            "orders_unfilled_notional": float(
                res.orders.get("unfilled_notional", pd.Series(dtype=float)).sum()
            ),
        }
    )

    sensitivity: list[dict[str, Any]] = []
    for assumed_return in s.delistings.sensitivity_returns:
        if np.isclose(assumed_return, s.delistings.unknown_return):
            scenario = summary
            unknown_events = [event for event in m.delisting_events if not event.identified_outcome]
        else:
            scenario_market = build_market(
                s, scores, unknown_delisting_return=float(assumed_return)
            )
            scenario_result = simulate(scenario_market, f, tiered)
            scenario = summarise(scenario_result.periods, f)
            unknown_events = [
                event for event in scenario_market.delisting_events if not event.identified_outcome
            ]
        sensitivity.append(
            {
                "unknown_delisting_return": float(assumed_return),
                "unknown_events": len(unknown_events),
                "cagr_net_of_fees": scenario["cagr_net_of_fees"],
                "excess_cagr_net": scenario["excess_cagr_net"],
                "max_drawdown_net": scenario["max_drawdown_net"],
            }
        )
    summary["delisting_sensitivity"] = sensitivity
    out = Path(s.project_root) / "runs" / run_id / tag
    write_outputs(out, res, summary, f)
    pd.DataFrame(sensitivity).to_csv(out / "fund_delisting_sensitivity.csv", index=False)
    catalog_sensitivity = m.extras.get("delisting_sensitivity")
    if isinstance(catalog_sensitivity, pd.DataFrame):
        catalog_sensitivity.to_csv(out / "fund_unknown_delistings.csv", index=False)

    from ..data.asx.universe import load_security_master
    from ..factors.pipeline import load_features
    from .risk_report import write_report

    feats = load_features(s)
    feats = feats[feats.index.get_level_values("date").isin(m.reviews)]
    names = load_security_master(s).set_index("symbol")["name"]
    summary["report"] = str(write_report(out, summary, m, res, feats, names, f))
    log.info("Fund %s/%s: %s", run_id, tag, json.dumps(summary, default=str))
    return summary
