"""CVXPY long-short dollar/sector/beta-neutral optimizer.

Maximises ``score @ w - turnover_lambda * |w - w_prev|_1`` subject to:

* ``sum(w) = 0``                              -- dollar neutral
* ``|w|_1 <= gross``                          -- gross leverage cap
* ``|w_i| <= per_name_max``                   -- per-name cap
* ``sum(w_i for i in sector) == 0``           -- sector neutral (optional)
* ``sum(w_i * beta_i) == 0``                  -- beta neutral (optional)

Falls back to a decile-style weight if CVXPY's solver returns infeasible
or fails to converge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..logging_setup import get_logger

log = get_logger(__name__)


def optimize_long_short(
    scores: pd.Series,
    sectors: pd.Series,
    betas: pd.Series,
    prev_w: pd.Series,
    gross: float = 2.0,
    per_name_max: float = 0.015,
    sector_neutral: bool = True,
    beta_neutral: bool = True,
    turnover_lambda: float = 0.001,
) -> pd.Series:
    """Solve the LP described in the module docstring."""
    try:
        import cvxpy as cp
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "cvxpy is required for the optimizer; install with pip install cvxpy"
        ) from e

    s = scores.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    syms = s.index.tolist()
    n = len(syms)
    sec = sectors.reindex(syms).fillna("Unknown").to_numpy()
    bet = betas.reindex(syms).fillna(1.0).to_numpy(dtype=float)
    prev = prev_w.reindex(syms).fillna(0.0).to_numpy(dtype=float)

    w = cp.Variable(n)
    obj = cp.Maximize(s.to_numpy() @ w - turnover_lambda * cp.norm1(w - prev))
    cons = [
        cp.sum(w) == 0,
        cp.norm1(w) <= gross,
        w >= -per_name_max,
        w <= per_name_max,
    ]
    if sector_neutral:
        for sct in pd.unique(sec):
            mask = (sec == sct).astype(float)
            cons.append(mask @ w == 0)
    if beta_neutral:
        cons.append(bet @ w == 0)

    prob = cp.Problem(obj, cons)
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver, verbose=False)
        except Exception as e:
            log.warning("%s failed (%s); trying next solver", solver, e)
            continue
        if w.value is not None and prob.status in ("optimal", "optimal_inaccurate"):
            break
    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        log.warning("Optimizer status=%s; returning zero weights", prob.status)
        return pd.Series(0.0, index=syms)
    weights = np.asarray(w.value).flatten()
    # Clip tiny solver slack so per-name caps are exact.
    weights = np.clip(weights, -per_name_max, per_name_max)
    return pd.Series(weights, index=syms, name="w")
