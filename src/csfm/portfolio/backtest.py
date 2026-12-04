"""Weekly long-short backtest engine.

Two construction modes:

* ``decile`` -- equal-weighted long-top-decile / short-bottom-decile
* ``cvxpy``  -- the optimiser in :mod:`csfm.portfolio.optimizer` (Phase 6)

PnL = sum( w_t * fwd_return_{t} ) - transaction costs - short-borrow,
sampled at the rebalance frequency. Weights are rebalanced weekly on the
``rebalance_freq`` cadence configured in ``conf/config.yaml``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd

from ..config import Settings
from ..data.store import load_prices
from ..data.universe import build_universe
from ..logging_setup import get_logger
from ..ml.ensemble import load_ensemble_scores
from ..ml.labels import compute_forward_returns
from ..ml.lgbm_ranker import load_lgbm_scores
from .costs import apply_costs, corwin_schultz_spread_bps

log = get_logger(__name__)

OptimizerKind = Literal["decile", "cvxpy"]


@dataclass
class BacktestResult:
    pnl: pd.Series  # daily compounded PnL of net portfolio
    weights: pd.DataFrame  # (rebalance_date, symbol) -> weight
    summary: dict


def _resolve_rebalance_dates(prices: pd.DataFrame, freq: str) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(np.sort(prices["date"].unique()))
    rebal = pd.date_range(cal.min(), cal.max(), freq=freq)
    snapped = pd.DatetimeIndex(
        [cal[int(cal.searchsorted(d, side="left"))] for d in rebal if d <= cal.max()]
    )
    return snapped.unique()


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


def _short_borrow_cost(w: pd.Series, s: Settings) -> float:
    """Borrow fee on the short book over one holding period: a cost, so >= 0."""
    short_gross = float(w.clip(upper=0).abs().sum())
    return short_gross * (s.costs.short_borrow_bps / 1e4) * (s.label.forward_horizon_days / 252.0)


def run_backtest(
    s: Settings,
    run_id: str = "default",
    optimizer: OptimizerKind = "decile",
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

    fwd = compute_forward_returns(prices, s.label.forward_horizon_days, s.label.delisting_return)[
        "fwd_ret"
    ]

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

    rebals = _resolve_rebalance_dates(prices, s.universe.rebalance_freq)
    rebals = rebals[
        (rebals >= pd.Timestamp(s.splits.test_start)) & (rebals <= pd.Timestamp(s.splits.test_end))
    ]

    weight_rows: list[pd.DataFrame] = []
    pnl_rows: list[dict] = []
    prev_w: pd.Series = pd.Series(dtype=float)
    for d in rebals:
        try:
            sc_t = scores.xs(d, level="date")
        except KeyError:
            continue
        if optimizer == "decile":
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

        try:
            r_fwd = fwd.xs(d, level="date").reindex(w.index).fillna(0.0)
        except KeyError:
            continue

        prev_aligned = prev_w.reindex(w.index).fillna(0.0)
        gross_pnl = float((w * r_fwd).sum())
        px_today = px.loc[[d]] if d in px.index else None
        cost_bps = apply_costs(s, prev_aligned, w, px_today)
        short_borrow = _short_borrow_cost(w, s)
        net_pnl = gross_pnl - cost_bps - short_borrow

        pnl_rows.append(
            {
                "date": d,
                "gross_pnl": gross_pnl,
                "cost": cost_bps,
                "short_borrow": short_borrow,
                "net_pnl": net_pnl,
                "turnover": float((w - prev_aligned).abs().sum()),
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

    summary = _summarise(pnl, freq_days=s.label.forward_horizon_days, rf=s.reporting.risk_free_rate)
    summary.update({"run_id": run_id, "optimizer": optimizer, "n_rebalances": len(pnl)})

    out = _persist_backtest(s, run_id, pnl, weights, summary)
    log.info("Backtest summary: %s", json.dumps(summary, indent=2, default=str))
    return {**summary, "outputs_dir": str(out)}


def _summarise(pnl: pd.DataFrame, freq_days: int = 5, rf: float = 0.02) -> dict:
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
