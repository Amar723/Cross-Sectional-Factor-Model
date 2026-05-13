"""IC-based factor selection with Benjamini-Hochberg FDR control.

For each factor we compute the daily Spearman rank-IC against the labels,
form an Information Coefficient time series, run a one-sample t-test
(Newey-West-adjusted standard error to handle autocorrelation), and then
keep factors that survive a target FDR using BH.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t


@dataclass
class FactorStat:
    name: str
    ic_mean: float
    ic_std: float
    icir: float
    t_stat: float
    p_value: float
    n_obs: int


def daily_rank_ic(factor: pd.Series, label: pd.Series) -> pd.Series:
    """Cross-sectional Spearman rank-IC per date."""
    df = pd.concat([factor.rename("f"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype=float)

    def _ic(g: pd.DataFrame) -> float:
        if len(g) < 5:
            return float("nan")
        rf = rankdata(g["f"].to_numpy())
        ry = rankdata(g["y"].to_numpy())
        c = np.corrcoef(rf, ry)
        return float(c[0, 1]) if c.shape == (2, 2) else float("nan")

    return df.groupby(level="date").apply(_ic).rename("ic")


def _newey_west_se(x: np.ndarray, lags: int = 5) -> float:
    """Newey-West HAC standard error of the mean."""
    x = x - x.mean()
    n = len(x)
    if n <= 1:
        return float("nan")
    var = float(np.dot(x, x)) / n
    for lag in range(1, lags + 1):
        if lag >= n:
            break
        w = 1.0 - lag / (lags + 1.0)
        cov = float(np.dot(x[lag:], x[:-lag])) / n
        var += 2.0 * w * cov
    return float(np.sqrt(max(var, 0.0) / n))


def factor_t_stat(ic: pd.Series, lags: int = 5) -> tuple[float, float]:
    """Newey-West-adjusted t-stat and two-sided p-value for IC mean != 0."""
    s = ic.dropna().to_numpy()
    if len(s) < 5:
        return float("nan"), float("nan")
    se = _newey_west_se(s, lags=lags)
    if not np.isfinite(se) or se == 0:
        return float("nan"), float("nan")
    tstat = float(s.mean() / se)
    pval = 2.0 * (1.0 - t.cdf(abs(tstat), df=len(s) - 1))
    return tstat, float(pval)


def benjamini_hochberg(pvals: np.ndarray, fdr: float = 0.10) -> np.ndarray:
    """Boolean mask of survivors at the given FDR via BH."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    finite = np.isfinite(p)
    out = np.zeros(n, dtype=bool)
    if not finite.any():
        return out
    order = np.argsort(p)
    ranked = p[order]
    thresh = (np.arange(1, n + 1) / n) * fdr
    passing = ranked <= thresh
    if not passing.any():
        return out
    cutoff = np.max(np.where(passing)[0])
    out[order[: cutoff + 1]] = True
    return out


def evaluate_factors(
    features: pd.DataFrame,
    labels: pd.Series,
    factor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute per-factor stats: IC mean, ICIR, t-stat, p-value, sample size."""
    factor_cols = factor_cols or list(features.columns)
    rows: list[FactorStat] = []
    for c in factor_cols:
        ic = daily_rank_ic(features[c], labels)
        if ic.empty:
            rows.append(
                FactorStat(
                    c, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), 0
                )
            )
            continue
        ic_mean = float(ic.mean())
        ic_std = float(ic.std())
        icir = ic_mean / ic_std if ic_std > 0 else float("nan")
        tstat, pval = factor_t_stat(ic)
        rows.append(FactorStat(c, ic_mean, ic_std, icir, tstat, pval, len(ic)))
    return pd.DataFrame([r.__dict__ for r in rows])


def select_factors(stats: pd.DataFrame, fdr: float = 0.10, min_abs_icir: float = 0.0) -> list[str]:
    """Apply BH FDR on the t-test p-values; intersect with an ICIR floor."""
    if stats.empty:
        return []
    survives = benjamini_hochberg(stats["p_value"].to_numpy(), fdr=fdr)
    icir_ok = stats["icir"].abs().fillna(0.0) >= min_abs_icir
    keep_mask = survives & icir_ok.to_numpy()
    return stats.loc[keep_mask, "name"].tolist()
