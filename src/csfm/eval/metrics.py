"""Evaluation metrics: IC, ICIR, decile spreads, exposure attribution.

These are the inputs for the run-level report renderer in
:mod:`csfm.eval.reports` and for the eval notebooks.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from ..ml.factor_selection import daily_rank_ic


def decile_spread(scores: pd.Series, fwd_returns: pd.Series, n_deciles: int = 10) -> pd.DataFrame:
    """Mean forward return per decile of the score, per date.

    Returns a long-form DataFrame with columns ``[date, decile, mean_ret, n]``
    and a ``spread = top - bottom`` row added per date as ``decile = -1``.
    """
    joined = pd.concat([scores.rename("score"), fwd_returns.rename("y")], axis=1).dropna()
    if joined.empty:
        return pd.DataFrame(columns=["date", "decile", "mean_ret", "n"])

    def _per_date(g: pd.DataFrame) -> pd.DataFrame:
        if len(g) < n_deciles:
            return pd.DataFrame(columns=["decile", "mean_ret", "n"])
        bins = pd.qcut(g["score"].rank(method="first"), n_deciles, labels=False, duplicates="drop")
        out = cast(
            pd.DataFrame,
            g.assign(decile=bins)
            .groupby("decile", as_index=False)["y"]
            .agg(mean_ret="mean", n="size"),
        )
        spread = pd.DataFrame(
            [
                {
                    "decile": -1,
                    "mean_ret": float(out["mean_ret"].iloc[-1] - out["mean_ret"].iloc[0]),
                    "n": int(out["n"].sum()),
                }
            ]
        )
        return pd.concat([out, spread], ignore_index=True)

    return joined.groupby(level="date", group_keys=True).apply(_per_date).reset_index()


def hit_rate(scores: pd.Series, fwd_returns: pd.Series) -> float:
    """Fraction of dates where the cross-sectional score correlation with returns is positive."""
    ic = daily_rank_ic(scores, fwd_returns)
    if ic.empty:
        return float("nan")
    return float((ic > 0).mean())


def turnover_stats(weights: pd.DataFrame) -> dict[str, float]:
    """Average and median turnover (sum of |Δw|) across rebalances."""
    if weights.empty or weights.shape[0] < 2:
        return {"avg_turnover": float("nan"), "median_turnover": float("nan")}
    diffs = weights.diff().abs().sum(axis=1)
    return {
        "avg_turnover": float(diffs.mean()),
        "median_turnover": float(diffs.median()),
    }


def factor_exposure_attribution(
    weights: pd.DataFrame,
    factor_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Per-rebalance factor exposure: ``sum(w_i * factor_i)`` for each factor."""
    if weights.empty or factor_panel.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for date, w in weights.iterrows():
        try:
            f = factor_panel.xs(date, level="date")
        except KeyError:
            continue
        common = w.index.intersection(f.index)
        if len(common) == 0:
            continue
        exp = (
            w.loc[common].fillna(0).to_numpy()[:, None] * f.loc[common].fillna(0).to_numpy()
        ).sum(axis=0)
        rows.append({"date": date, **dict(zip(f.columns, exp, strict=False))})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def equity_curve(pnl: pd.Series) -> pd.Series:
    """Compounded equity curve from a per-period return series."""
    return (1.0 + pnl.fillna(0.0)).cumprod()


def drawdown(pnl: pd.Series) -> pd.Series:
    eq = equity_curve(pnl)
    return eq / eq.cummax() - 1.0


def annualised(pnl: pd.Series, periods_per_year: float = 50.4, rf: float = 0.0) -> dict[str, float]:
    if pnl.empty:
        return {"ann_return": float("nan"), "ann_vol": float("nan"), "sharpe": float("nan")}
    r = pnl.dropna()
    ar = float(r.mean() * periods_per_year)
    av = float(r.std() * np.sqrt(periods_per_year))
    sharpe = float((ar - rf) / av) if av > 0 else float("nan")  # same convention as the backtest
    dd = float(drawdown(r).min())
    return {"ann_return": ar, "ann_vol": av, "sharpe": sharpe, "max_drawdown": dd}
