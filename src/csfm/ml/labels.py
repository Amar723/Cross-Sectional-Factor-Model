"""Forward-return labels with cross-sectional demean and winsorisation.

A label at date ``t`` for symbol ``s`` is the 5-day forward log return
(``close_{t+5} / close_t``) minus the cross-sectional mean of all symbols
on date ``t``. Winsorised at ``label.winsorize_pct``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings


def compute_forward_returns(
    prices: pd.DataFrame,
    horizon: int = 5,
) -> pd.DataFrame:
    """Forward log return per (date, symbol).

    Aligns: for each date ``t``, value = log(adj_close_{t+horizon} / adj_close_t).
    Returns a long-format DataFrame indexed (date, symbol).
    """
    df = prices.sort_values(["symbol", "date"]).reset_index(drop=True).copy()
    df["fwd_close"] = df.groupby("symbol", sort=False)["adj_close"].shift(-horizon)
    df["fwd_ret"] = np.log(df["fwd_close"] / df["adj_close"])
    return df.set_index(["date", "symbol"])[["fwd_ret"]]


def compute_labels(s: Settings, prices: pd.DataFrame) -> pd.Series:
    """Cross-sectionally demeaned, winsorised forward returns.

    Order: winsorize first (clip raw outliers), then demean per date so the
    final label has zero cross-sectional mean by construction.
    """
    fwd = compute_forward_returns(prices, horizon=s.label.forward_horizon_days)["fwd_ret"]
    lo, hi = s.label.winsorize_pct
    qlo = fwd.groupby(level="date").transform(lambda x: x.quantile(lo))
    qhi = fwd.groupby(level="date").transform(lambda x: x.quantile(hi))
    fwd = fwd.clip(lower=qlo, upper=qhi)
    if s.label.cross_sectional_demean:
        means = fwd.groupby(level="date").transform("mean")
        fwd = fwd - means
    return fwd.rename("label")
