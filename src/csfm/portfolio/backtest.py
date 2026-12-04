"""Backtest engine.

Three ways to turn scores into weights on each rebalance date:

* ``top_n``  -- long-only, equal weight, the ``portfolio.top_n`` best scores (default)
* ``decile`` -- equal-weighted long top-decile / short bottom-decile
* ``cvxpy``  -- the optimiser in :mod:`csfm.portfolio.optimizer`

Rebalance dates are the dates the model scored. Each book is held to the next
rebalance and earns the holding-period return (delisted names take
``label.delisting_return``), less transaction costs and, for shorts, borrow.
Results are reported against the benchmark (``universe.benchmark_symbol``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd

from ..config import Settings
from ..data.store import load_prices
from ..data.universe import build_universe
from ..logging_setup import get_logger
from ..ml.ensemble import load_ensemble_scores
from ..ml.labels import holding_returns
from ..ml.lgbm_ranker import load_lgbm_scores
from .costs import apply_costs, corwin_schultz_spread_bps

log = get_logger(__name__)

OptimizerKind = Literal["top_n", "decile", "cvxpy"]


@dataclass
class BacktestResult:
    pnl: pd.Series  # daily compounded PnL of net portfolio
    weights: pd.DataFrame  # (rebalance_date, symbol) -> weight
    summary: dict


def _top_n_weights(scores_t: pd.Series, n: int) -> pd.Series:
    """Long-only, equal weight across the ``n`` highest scores."""
    top = scores_t.dropna().nlargest(n)
    return pd.Series(1.0 / len(top), index=top.index) if len(top) else pd.Series(dtype=float)


def _decile_weights(
    scores_t: pd.Series,
    long_q: float,
    short_q: float,
    gross: float,
    per_name_max: float,
) -> pd.Series:
    """Equal-weight long top-quantile, short bottom-quantile, scale to gross leverage."""
    s = scores_t.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    lo, hi = s.quantile(short_q), s.quantile(long_q)
    longs = s[s >= hi].index
    shorts = s[s <= lo].index
    w = pd.Series(0.0, index=s.index)
    if len(longs):
        w.loc[longs] = (gross / 2.0) / len(longs)
    if len(shorts):
        w.loc[shorts] = -(gross / 2.0) / len(shorts)
    return w.clip(lower=-per_name_max, upper=per_name_max)


def _cvxpy_weights(
    scores_t: pd.Series,
    sectors: pd.Series,
    betas: pd.Series,
    prev_w: pd.Series,
    s: Settings,
) -> pd.Series:
    from .optimizer import optimize_long_short

    return optimize_long_short(
        scores=scores_t,
        sectors=sectors,
        betas=betas,
        prev_w=prev_w,
        gross=s.portfolio.gross_leverage,
        per_name_max=s.portfolio.per_name_max_weight,
        sector_neutral=s.portfolio.sector_neutral,
        beta_neutral=s.portfolio.beta_neutral,
        turnover_lambda=s.portfolio.turnover_penalty,
    )


def _load_betas(s: Settings, prices: pd.DataFrame) -> pd.Series:
    """A static beta-vs-benchmark per symbol, computed from in-sample log returns."""
    bench = prices[prices["symbol"] == s.universe.benchmark_symbol].set_index("date")["adj_close"]
    bench_ret = np.log(bench).diff()
    out = {}
    for sym, sub in prices.groupby("symbol"):
        series = sub.set_index("date")["adj_close"]
        ret = cast(pd.Series, np.log(series)).diff()
        joined = pd.concat([ret.rename("r"), bench_ret.rename("b")], axis=1).dropna()
        if len(joined) < 100:
            out[sym] = 1.0
            continue
        cov = float(np.cov(joined["r"], joined["b"])[0, 1])
        var = float(joined["b"].var())
        out[sym] = cov / var if var > 0 else 1.0
    return pd.Series(out, name="beta")


def _short_borrow_cost(w: pd.Series, s: Settings, years: float) -> float:
    """Borrow fee on the short book over a holding period of ``years``: a cost, so >= 0."""
    short_gross = float(w.clip(upper=0).abs().sum())
    return short_gross * (s.costs.short_borrow_bps / 1e4) * years


def run_backtest(
    s: Settings,
    run_id: str = "default",
    optimizer: OptimizerKind = "top_n",
    score_source: str = "auto",
) -> dict:
    """End-to-end backtest using stored model scores.

    ``score_source`` may be ``"ensemble"``, ``"lgbm"``, or ``"auto"`` (try
    ensemble first, fall back to lgbm).
    """
    scores = pd.Series(dtype=float)
    if score_source in ("auto", "ensemble"):
        scores = load_ensemble_scores(s, run_id)
    if scores.empty and score_source in ("auto", "lgbm"):
        scores = load_lgbm_scores(s, run_id)
    if scores.empty:
        raise RuntimeError(
            f"No scores for run '{run_id}'. Train a model first (`csfm train lgbm`)."
        )
    prices = load_prices(s)
    universe = build_universe(s, refresh=False)
    sectors = universe.set_index("symbol")["sector"]
    betas = _load_betas(s, prices) if optimizer == "cvxpy" else pd.Series(dtype=float)

    # Cost inputs, smoothed over 20 days (single-day Corwin-Schultz and volume are too noisy).
    px = prices.sort_values(["symbol", "date"]).copy()
    by_sym = px.groupby("symbol")
    cs = corwin_schultz_spread_bps(
        px["high"], px["low"], by_sym["high"].shift(), by_sym["low"].shift(), floor_bps=0.0
    )
    px["half_spread_bps"] = cs.groupby(px["symbol"]).transform(
        lambda x: x.rolling(20, min_periods=5).mean()
    )
    px["adv"] = (
        (px["close"] * px["volume"])
        .groupby(px["symbol"])
        .transform(lambda x: x.rolling(20, min_periods=5).mean())
    )
    px = px.set_index("date").sort_index()

    rebals = pd.DatetimeIndex(np.sort(scores.index.get_level_values("date").unique()))
    rebals = rebals[
        (rebals >= pd.Timestamp(s.splits.test_start)) & (rebals <= pd.Timestamp(s.splits.test_end))
    ]
    hold = holding_returns(prices, rebals, s.label.delisting_return)
    bench_sym = s.universe.benchmark_symbol

    weight_rows: list[pd.DataFrame] = []
    pnl_rows: list[dict] = []
    prev_w: pd.Series = pd.Series(dtype=float)
    for d, d_next in pairwise(rebals):
        sc_t = scores.xs(d, level="date")
        if optimizer == "top_n":
            w = _top_n_weights(sc_t, s.portfolio.top_n)
        elif optimizer == "decile":
            w = _decile_weights(
                sc_t,
                long_q=s.portfolio.long_quantile,
                short_q=s.portfolio.short_quantile,
                gross=s.portfolio.gross_leverage,
                per_name_max=s.portfolio.per_name_max_weight,
            )
        else:
            sec = sectors.reindex(sc_t.index).fillna("Unknown")
            bet = betas.reindex(sc_t.index).fillna(1.0)
            w = _cvxpy_weights(sc_t, sec, bet, prev_w.reindex(sc_t.index).fillna(0.0), s)
        if w.empty:
            continue

        r_all = hold.xs(d, level="date") if d in hold.index.get_level_values("date") else None
        if r_all is None:
            continue
        r_hold = r_all.reindex(w.index)
        names = w.index.union(prev_w.index)
        prev_aligned = prev_w.reindex(names).fillna(0.0)
        w_all = w.reindex(names).fillna(0.0)
        gross_pnl = float((w * r_hold.fillna(0.0)).sum())
        px_today = px.loc[[d]] if d in px.index else None
        cost_bps = apply_costs(s, prev_aligned, w_all, px_today)
        short_borrow = _short_borrow_cost(w, s, (d_next - d).days / 365.25)
        net_pnl = gross_pnl - cost_bps - short_borrow

        pnl_rows.append(
            {
                "date": d,
                "bench": float(r_all.get(bench_sym, np.nan)),
                "n_no_return": int(r_hold.isna().sum()),
                "gross_pnl": gross_pnl,
                "cost": cost_bps,
                "short_borrow": short_borrow,
                "net_pnl": net_pnl,
                "turnover": float((w_all - prev_aligned).abs().sum()),
                "n_long": int((w > 0).sum()),
                "n_short": int((w < 0).sum()),
            }
        )
        weight_rows.append(w.rename(d).to_frame().T.rename_axis("date"))
        prev_w = w

    pnl = (
        pd.DataFrame(pnl_rows).set_index("date") if pnl_rows else pd.DataFrame(columns=["net_pnl"])
    )
    weights = pd.concat(weight_rows) if weight_rows else pd.DataFrame()

    ppy = _periods_per_year(pnl.index)
    summary = _summarise(pnl, freq_days=252 / ppy, rf=s.reporting.risk_free_rate)
    summary.update(_vs_benchmark(pnl, ppy))
    summary.update(
        {
            "run_id": run_id,
            "optimizer": optimizer,
            "n_rebalances": len(pnl),
            "periods_per_year": ppy,
        }
    )

    out = _persist_backtest(s, run_id, pnl, weights, summary)
    log.info("Backtest summary: %s", json.dumps(summary, indent=2, default=str))
    return {**summary, "outputs_dir": str(out)}


def _periods_per_year(dates: pd.Index) -> float:
    """Rebalances per year, from the spacing of the rebalance dates (12 for monthly)."""
    d = pd.DatetimeIndex(dates)
    if len(d) < 2:
        return 12.0
    mean_gap_days = float(np.mean((d[1:] - d[:-1]).total_seconds())) / 86400
    return 365.25 / mean_gap_days


def _vs_benchmark(pnl: pd.DataFrame, ppy: float) -> dict:
    """Compound growth, excess return, tracking error and hit rate against the benchmark."""
    if pnl.empty or "bench" not in pnl or pnl["bench"].isna().all():
        return {}
    both = pnl[["net_pnl", "bench"]].dropna().astype(float)
    r, b = both["net_pnl"], both["bench"]
    years = len(both) / ppy
    cagr, bench_cagr = (float(np.prod(1.0 + x.to_numpy()) ** (1 / years) - 1) for x in (r, b))
    excess = r - b
    te = float(excess.std() * np.sqrt(ppy))
    bench_eq = (1.0 + b).cumprod()
    return {
        "cagr": cagr,
        "bench_cagr": bench_cagr,
        "excess_cagr": cagr - bench_cagr,
        "tracking_error": te,
        "information_ratio": float(excess.mean() * ppy / te) if te > 0 else float("nan"),
        "hit_rate_vs_bench": float((excess > 0).mean()),
        "bench_max_dd": float((bench_eq / bench_eq.cummax() - 1.0).min()),
        "avg_cost": float(pnl["cost"].mean()) if "cost" in pnl else float("nan"),
    }


def _summarise(pnl: pd.DataFrame, freq_days: float = 5, rf: float = 0.02) -> dict:
    if pnl.empty:
        return {
            "sharpe": float("nan"),
            "ann_return": float("nan"),
            "ann_vol": float("nan"),
            "max_dd": float("nan"),
        }
    r = pnl["net_pnl"].astype(float)
    periods_per_year = 252 / freq_days
    ann_ret = float(r.mean() * periods_per_year)
    ann_vol = float(r.std() * np.sqrt(periods_per_year))
    sharpe = float((ann_ret - rf) / ann_vol) if ann_vol > 0 else float("nan")
    eq = (1.0 + r).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min())
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "avg_turnover": float(pnl.get("turnover", pd.Series([0.0])).mean()),
    }


def _persist_backtest(
    s: Settings, run_id: str, pnl: pd.DataFrame, weights: pd.DataFrame, summary: dict
) -> Path:
    out = Path(s.project_root) / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    if not pnl.empty:
        pnl.reset_index().to_parquet(out / "backtest_pnl.parquet", index=False)
    if not weights.empty:
        weights.reset_index().to_parquet(out / "backtest_weights.parquet", index=False)
    (out / "backtest_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return out
