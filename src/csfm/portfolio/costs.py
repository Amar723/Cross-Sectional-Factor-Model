"""Transaction-cost model.

``cost = (fixed_bps + half_spread_bps + impact_bps) * |delta_w|``

* ``fixed_bps`` -- fixed commission (default 5 bps per dollar traded).
* ``half_spread_bps`` -- Corwin-Schultz proxy from the daily High/Low
  series; falls back to a configurable floor when the proxy is undefined
  (e.g. when consecutive HL ranges are degenerate).
* ``impact_bps`` -- Almgren-style sqrt impact:
  ``impact_coefficient * sqrt(participation)`` where participation =
  |delta_w| / mean dollar volume. Returned in bps.

The function :func:`apply_costs` returns total cost as a fraction of NAV
(not bps) -- so subtract it directly from a return.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings


def corwin_schultz_spread_bps(
    high: pd.Series,
    low: pd.Series,
    prev_high: pd.Series,
    prev_low: pd.Series,
    floor_bps: float = 2.0,
) -> pd.Series:
    """Two-day Corwin-Schultz spread estimator (Hong et al, 2015 simplification).

    Returns the *half* spread in basis points. NaN-safe; falls back to ``floor_bps``.
    """
    beta = np.log(high / low) ** 2 + np.log(prev_high / prev_low) ** 2
    gamma = np.log(np.maximum(high, prev_high) / np.minimum(low, prev_low)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(
        gamma / (3 - 2 * np.sqrt(2))
    )
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    half_spread_bps = spread.clip(lower=0).fillna(0) * 1e4 / 2.0
    return half_spread_bps.clip(lower=floor_bps)


def apply_costs(
    s: Settings,
    prev_w: pd.Series,
    new_w: pd.Series,
    px_on_date: pd.DataFrame | None,
) -> float:
    """Total cost (as fraction of NAV) for trading from ``prev_w`` to ``new_w``."""
    delta = (new_w.fillna(0) - prev_w.fillna(0)).abs()
    if delta.empty:
        return 0.0

    fixed_bps = s.costs.fixed_bps
    half_spread_bps = pd.Series(s.costs.half_spread_floor_bps, index=delta.index)
    impact_bps = pd.Series(0.0, index=delta.index)

    if px_on_date is not None and isinstance(px_on_date, pd.DataFrame):
        idx = px_on_date["symbol"] if "symbol" in px_on_date.columns else px_on_date.index
        df = px_on_date.set_index(idx) if "symbol" in px_on_date.columns else px_on_date
        # Caller supplies a smoothed Corwin-Schultz estimate; half the daily range is volatility, not spread.
        if "half_spread_bps" in df.columns:
            floor = s.costs.half_spread_floor_bps
            half_spread_bps = (
                df["half_spread_bps"].reindex(delta.index).clip(lower=floor).fillna(floor)
            )
        if "volume" in df.columns and "close" in df.columns:
            # One thin day would blow up participation; prefer the rolling average when given.
            adv = (df["adv"] if "adv" in df.columns else df["close"] * df["volume"]).reindex(
                delta.index
            )
            participation: pd.Series = (delta * 1.0e7) / adv.replace(
                0, np.nan
            )  # rough; assumes $10M NAV
            impact_bps = (s.costs.impact_coefficient * np.sqrt(participation.clip(lower=0))).fillna(
                0
            ) * 1e4

    cost_bps = fixed_bps + half_spread_bps + impact_bps
    cost = float((cost_bps * delta).sum() / 1e4)
    return cost
