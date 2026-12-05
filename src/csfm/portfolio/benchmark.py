"""Self-built total-return Small Ordinaries proxy.

EODHD carries only the price index (AXSO, stored as ``XSO``), which ignores dividends.
This proxy follows the index's shape: at each review date, the companies ranked
``fund.bench_rank_lo`` to ``fund.bench_rank_hi`` by point-in-time market cap, weighted
by market cap, earning dividend-adjusted holding-period returns (delistings included).
It is not the real index: no free-float adjustment, no S&P liquidity screens, and
membership resets every month rather than quarterly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings


def bench_weights(elig_at: pd.DataFrame, s: Settings) -> pd.Series:
    """Market-cap weights of the proxy's members from one date's eligibility rows."""
    rank = elig_at["mcap_rank"]
    members = elig_at[(rank >= s.fund.bench_rank_lo) & (rank <= s.fund.bench_rank_hi)]
    mcap = members.set_index("symbol")["mcap"].astype(float)
    mcap = mcap[mcap > 0]
    return mcap / mcap.sum() if len(mcap) else mcap


def bench_returns(weights: dict[pd.Timestamp, pd.Series], period_ret: pd.DataFrame) -> pd.Series:
    """Weighted period returns; a member with no return that period is left out."""
    out = {}
    for d, w in weights.items():
        if d not in period_ret.index or w.empty:
            continue
        r = period_ret.loc[d].reindex(w.index).to_numpy(dtype=float)
        wv = w.to_numpy(dtype=float)
        ok = ~np.isnan(r)
        out[d] = float((wv[ok] * r[ok]).sum() / wv[ok].sum()) if ok.any() else float("nan")
    return pd.Series(out, name="bench").sort_index()
