"""A few signals, chosen once before the test period and then frozen.

Replaces LightGBM, which showed no out-of-sample skill (run ``fund12m``). The rule is
mechanical and uses only data whose 12-month result was known before the test starts:

1. Selection window: review dates ``composite.select_start`` to ``composite.select_end``
   (January 2010 to December 2019, so every label ends by December 2020). Eligible stocks
   only. Before 2018 the eligible set is survivors only (EODHD share-count coverage).
2. Each factor: monthly rank IC against the 12-month return, Newey-West t-stat with
   ``nw_lags`` lags (the 12-month labels overlap), two-sided p-value.
3. A factor qualifies if it survives Benjamini-Hochberg at ``fdr`` across all factors.
4. Factors are grouped into the families below; a family contributes at most its
   qualifying factor with the largest |t|.
5. At most ``max_families`` families, largest |t| first. Sign = sign of the window IC.
6. Score = equal-weight mean of the signed factor z-scores. No weights are fitted to
   returns, and nothing is re-selected during the test period.

Note: single-factor ICs over the test years were looked at while diagnosing LightGBM, so
the switch itself was prompted by test results; the selection below cannot see them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger
from .dataset import build_dataset
from .factor_selection import benjamini_hochberg, daily_rank_ic, factor_t_stat

log = get_logger(__name__)

FAMILIES: dict[str, list[str]] = {
    "value": [
        "book_to_market",
        "earnings_yield",
        "sales_yield",
        "fcf_yield",
        "ebit_to_ev",
        "ev_to_sales",
        "dividend_yield",
    ],
    "quality": [
        "roe",
        "roa",
        "roic",
        "gross_margin",
        "asset_turnover",
        "accruals",
        "interest_coverage",
        "gross_profit_to_assets",
        "fcf_to_sales",
        "earnings_stability",
        "f_score_proxy",
        "payout_ratio",
    ],
    "investment": ["asset_growth_neg", "capex_to_sales"],
    "leverage": ["leverage"],
    "growth": ["sales_growth_3y", "eps_growth_yoy", "margin_trend_4q"],
    "momentum": ["mom_12_1", "mom_6_1", "mom_3_1", "dist_52w_high", "macd_hist", "adx_14", "obv_z"],
    "reversal": [
        "ret_1d",
        "ret_5d",
        "ret_21d",
        "rev_1w",
        "rev_1m",
        "max_ret_21d",
        "rsi_14",
        "bollinger_pos",
        "vwap_dev_5d",
        "overnight_ret",
        "intraday_ret",
        "gap_size",
    ],
    "risk": [
        "vol_20d",
        "vol_60d",
        "vol_252d",
        "ewma_vol",
        "downside_vol_20d",
        "beta_252d",
        "beta_sq",
        "idio_vol_60d",
        "max_drawdown_60d",
        "pca1_loading",
    ],
    "liquidity": [
        "amihud_illiq_20d",
        "roll_spread",
        "log_dollar_vol_20d",
        "zero_ret_days_21d",
        "vol_spike_z",
    ],
}
FAMILY_OF = {f: fam for fam, fs in FAMILIES.items() for f in fs}


def select_signals(
    X: pd.DataFrame, y: pd.Series, fdr: float, max_families: int, nw_lags: int
) -> pd.DataFrame:
    """Per-factor window statistics and the ``selected`` / ``sign`` decision."""
    rows = []
    for col in X.columns:
        ic = daily_rank_ic(X[col], y).dropna()
        t, p = factor_t_stat(ic, lags=nw_lags)
        rows.append(
            {
                "factor": col,
                "family": FAMILY_OF.get(col, "other"),
                "mean_ic": float(ic.mean()) if len(ic) else np.nan,
                "months": len(ic),
                "t_stat": t,
                "p_value": p,
            }
        )
    stats = pd.DataFrame(rows)
    stats["qualifies"] = benjamini_hochberg(stats["p_value"].to_numpy(), fdr=fdr)
    stats["abs_t"] = stats["t_stat"].abs()
    best = (
        stats[stats["qualifies"]]
        .sort_values("abs_t", ascending=False)
        .drop_duplicates("family")
        .head(max_families)
    )
    stats["selected"] = stats["factor"].isin(best["factor"])
    stats["sign"] = np.where(stats["selected"], np.sign(stats["mean_ic"]), 0).astype(int)
    return stats.sort_values("abs_t", ascending=False).reset_index(drop=True)


def composite_scores(X: pd.DataFrame, signals: dict[str, int]) -> pd.Series:
    """Equal-weight mean of the signed z-scores of the frozen signals."""
    cols = list(signals)
    signed = X[cols].astype(float) * pd.Series(signals, dtype=float)
    return signed.mean(axis=1).rename("score")


def train_composite(s: Settings, run_id: str) -> dict[str, Any]:
    """Select once on the window, freeze, score every date, persist like a model run."""
    c = s.models.composite
    ds = build_dataset(s)
    dates = pd.DatetimeIndex(ds.dates)
    window = (
        np.asarray((dates >= pd.Timestamp(c.select_start)) & (dates <= pd.Timestamp(c.select_end)))
        & ds.y.notna().to_numpy()
    )
    stats = select_signals(ds.X.loc[window], ds.y.loc[window], c.fdr, c.max_families, c.nw_lags)
    chosen = stats[stats["selected"]]
    signals = dict(zip(chosen["factor"].astype(str), chosen["sign"].astype(int), strict=True))
    if not signals:
        raise RuntimeError("No factor survived the selection rule; nothing to score.")
    scores = composite_scores(ds.X, signals)

    test = np.asarray(dates >= pd.Timestamp(s.splits.test_start)) & ds.y.notna().to_numpy()
    ic = daily_rank_ic(scores[test], ds.y[test]).dropna()
    t_test, _ = factor_t_stat(ic, lags=c.nw_lags)
    out = Path(s.project_root) / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    frame = scores.reset_index()
    frame["date"] = pd.to_datetime(frame["date"])
    frame.to_parquet(out / "scores_composite.parquet", index=False)
    stats.to_csv(out / "composite_selection.csv", index=False)
    summary = {
        "run_id": run_id,
        "signals": signals,
        "families": {k: FAMILY_OF.get(k, "other") for k in signals},
        "window": [c.select_start, c.select_end],
        "window_months": int(chosen["months"].max()) if len(chosen) else 0,
        "test_ic_mean": float(ic.mean()) if len(ic) else float("nan"),
        "test_ic_t_nw": t_test,
        "test_months": len(ic),
    }
    (out / "composite_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Composite %s: %s", run_id, json.dumps(summary, default=str))
    return summary


def load_composite_scores(s: Settings, run_id: str) -> pd.Series:
    p = Path(s.project_root) / "runs" / run_id / "scores_composite.parquet"
    if not p.exists():
        return pd.Series(dtype=float, name="score")
    frame = pd.read_parquet(p)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = frame["symbol"].astype(str)
    return frame.set_index(["date", "symbol"])["score"]


# Datt Capital's public description ("cash-generative stocks on lower earnings multiples",
# quality, strong balance sheets), plus low volatility. CHOSEN WITH HINDSIGHT: these factors
# were picked after seeing 2021-2026 results, so the screen is illustrative and is never
# backtested or presented as evidence.
DATT_SCREEN = {"fcf_yield": 1, "ebit_to_ev": 1, "roe": 1, "vol_60d": -1}
LIC_NAME = r"\bFund\b|Income|Trust|Investment|^Wam\b|Leaders|Maximiser|Opportunities Company"


def datt_screen(s: Settings, top: int = 20) -> pd.DataFrame:
    """Top ``top`` eligible names on the latest date by the hindsight Datt-style screen."""
    from ..data.asx.universe import load_eligibility, load_security_master
    from ..factors.pipeline import load_features

    feats = load_features(s)
    last = feats.index.get_level_values("date").max()
    at = pd.DataFrame(feats.xs(last, level="date"))
    master = load_security_master(s).set_index("symbol")
    # EODHD labels listed investment companies/trusts as common stock; drop them here.
    # shortcut: name heuristic inside fund-like industries; a vendor LIC flag would be better
    industry = master["industry"].reindex(at.index).fillna("")
    name = master["name"].reindex(at.index).fillna("")
    fund_like = industry.str.contains("Asset Management|Investment Banking", case=False) & (
        name.str.contains(LIC_NAME, case=False, regex=True)
    )
    at = at[~fund_like.to_numpy()]
    score = composite_scores(at, DATT_SCREEN).sort_values(ascending=False)
    elig = load_eligibility(s)
    elig = elig[pd.to_datetime(elig["date"]) == pd.to_datetime(elig["date"]).max()]
    info = elig.set_index("symbol")[["sector", "mcap", "adv_median"]]
    names = master["name"]
    out = pd.DataFrame({"score": score.head(top)})
    out["name"] = out.index.map(names.to_dict())
    out = out.join(info).join(at[list(DATT_SCREEN)])
    out["date"] = last
    return out.rename_axis("symbol").reset_index()
