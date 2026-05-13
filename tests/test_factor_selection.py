"""Factor-IC stats and BH FDR survivors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.factor_selection import (
    benjamini_hochberg,
    daily_rank_ic,
    evaluate_factors,
    factor_t_stat,
    select_factors,
)


def _panel(n_dates: int = 60, n_syms: int = 30, signal: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    rows = []
    for d in dates:
        eps = rng.standard_normal(n_syms)
        # f_good correlates with y; f_noise does not
        y = signal * eps + rng.standard_normal(n_syms) * (1 - signal)
        for i, sym in enumerate(f"S{i:03d}" for i in range(n_syms)):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "f_good": eps[i],
                    "f_noise": rng.standard_normal(),
                    "y": y[i],
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"])
    return df[["f_good", "f_noise"]], df["y"]


def test_daily_ic_recovers_signal():
    feats, y = _panel(signal=0.6, n_dates=120)
    ic = daily_rank_ic(feats["f_good"], y)
    assert ic.mean() > 0.1


def test_t_stat_reasonable_for_real_signal():
    feats, y = _panel(signal=0.6, n_dates=120)
    ic = daily_rank_ic(feats["f_good"], y)
    tstat, pval = factor_t_stat(ic)
    assert tstat > 2.0
    assert pval < 0.05


def test_bh_fdr_returns_only_signal_factors():
    feats, y = _panel(signal=0.7, n_dates=200)
    stats = evaluate_factors(feats, y)
    keep = select_factors(stats, fdr=0.05)
    assert "f_good" in keep
    assert "f_noise" not in keep


def test_bh_handles_all_nan_p_values():
    p = np.array([np.nan, np.nan, np.nan])
    out = benjamini_hochberg(p, fdr=0.10)
    assert out.dtype == bool
    assert not out.any()


def test_bh_basic_correctness():
    # 4 hypotheses, 2 truly significant
    p = np.array([0.001, 0.008, 0.04, 0.5])
    out = benjamini_hochberg(p, fdr=0.05)
    assert out[0] and out[1]
    assert not out[3]
