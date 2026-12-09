"""Risk report for a fund run: what the rules say is *reported, not constrained*.

Style exposures are holding-weighted averages of the factors' monthly z-scores
(0 = the average eligible stock), so +0.5 on ``vol_60d`` means the book leans half a
standard deviation towards volatile names. Size uses log market cap, z-scored the same
way. Beta is ex post, from monthly fund and benchmark returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import FundCfg
from .fund import TURNOVER_REASONS, Market, SimResult, apply_fees

STYLE = {
    "size (log mcap)": "log_mcap",
    "value (FCF yield)": "fcf_yield",
    "value (earnings yield)": "earnings_yield",
    "momentum (12-1m)": "mom_12_1",
    "volatility (60d)": "vol_60d",
    "quality (ROE)": "roe",
}
DRIVERS = [
    "fcf_yield",
    "ebit_to_ev",
    "earnings_yield",
    "roe",
    "fcf_to_sales",
    "asset_growth_neg",
    "mom_12_1",
    "dist_52w_high",
    "rev_1m",
    "vol_60d",
]


def style_exposures(holdings: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """(date x style) weighted z-score of the book; ``feats`` indexed (date, symbol)."""
    z = feats.copy()
    if "log_mcap" in z:
        g = z["log_mcap"].groupby(level="date")
        z["log_mcap"] = (z["log_mcap"] - g.transform("mean")) / g.transform("std")
    rows = {}
    for d, book in holdings.groupby("date"):
        if d not in z.index.get_level_values("date"):
            continue
        at = z.xs(d, level="date")
        w = book.set_index("symbol")["weight"]
        w = w / w.sum()
        rows[d] = {
            label: float((at[col].reindex(w.index).fillna(0.0) * w).sum())
            for label, col in STYLE.items()
            if col in at
        }
    return pd.DataFrame(rows).T.sort_index()


def liquidity_profile(book: pd.DataFrame, adv: pd.Series, f: FundCfg) -> dict[str, float]:
    """Share of the fund (cash included) saleable within 1, 5, 10 and 20 days."""
    w = book.set_index("symbol")["weight"]
    per_day = (adv.reindex(w.index).fillna(0.0) * f.liquidity_participation / f.nav).clip(lower=0)
    cash = 1.0 - float(w.sum())
    return {f"{k}d": float(np.minimum(w, per_day * k).sum() + cash) for k in (1, 5, 10, 20)}


def beta(periods: pd.DataFrame) -> float:
    p = periods.dropna(subset=["bench"])
    var = float(p["bench"].var())
    return float(np.cov(p["ret"], p["bench"])[0, 1] / var) if var > 0 else float("nan")


def live_book_table(
    m: Market, res: SimResult, feats: pd.DataFrame, names: pd.Series, f: FundCfg
) -> pd.DataFrame:
    """The book decided at the last review, with liquidity and the factors behind each pick."""
    live = res.live_book.copy()
    if live.empty:
        return live
    d = live["date"].iloc[0]
    adv = m.adv.loc[d]
    at = feats.xs(d, level="date") if d in feats.index.get_level_values("date") else None
    live["name"] = live["symbol"].map(names)
    live["adv_a$m"] = live["symbol"].map(adv) / 1e6
    live["position_a$m"] = live["weight"] * f.nav / 1e6
    live["days_to_exit"] = live["position_a$m"] / (live["adv_a$m"] * f.liquidity_participation)
    if at is not None:
        cols = [c for c in DRIVERS if c in at]

        def why(sym: str) -> str:
            if sym not in at.index:
                return ""
            z = pd.Series(at[cols].to_numpy(dtype=float)[at.index.get_loc(sym)], index=cols)
            z["vol_60d"] = -z.get("vol_60d", 0.0)  # low volatility is the favourable side
            top = z.sort_values(ascending=False).head(3)
            return ", ".join(
                f"{str(k).replace('vol_60d', 'low_vol')} {float(v):+.1f}" for k, v in top.items()
            )

        live["strongest_factors_z"] = live["symbol"].map(why)
    return live.sort_values("rank").reset_index(drop=True)


def write_report(
    out: Path,
    summary: dict,
    m: Market,
    res: SimResult,
    feats: pd.DataFrame,
    names: pd.Series,
    f: FundCfg,
) -> Path:
    """Markdown report plus CSVs: headline, pass/fail, risk exposures and the live book."""
    p = apply_fees(res.periods, f)
    styles = style_exposures(res.holdings, feats)
    styles.to_csv(out / "risk_style_exposures.csv")
    by_sector = res.holdings.groupby(["date", "sector"])["weight"].sum()
    sectors = by_sector.unstack(fill_value=0).astype(float)  # noqa: PD010
    sectors.to_csv(out / "risk_sector_weights.csv")
    last = res.live_book
    liq = liquidity_profile(last, m.adv.loc[last["date"].iloc[0]], f) if len(last) else {}
    live = live_book_table(m, res, feats, names, f)
    live.to_csv(out / "live_book.csv", index=False)

    def pct(x: float) -> str:
        return f"{x:+.1%}" if pd.notna(x) else "n/a"

    lines = [
        f"# Fund report: {summary['run_id']} ({summary['start']} to {summary['end']})",
        "",
        "Rules: `docs/fund_rules.md` (pre-registered). A$50m fund size is an assumption.",
        "",
        f"## Verdict: **{'PASS' if summary['pass'] else 'FAIL'}**",
        "",
        "| Test | Result |",
        "|---|---|",
        f"| Beats benchmark after fees | {summary['pass_beats_benchmark']} "
        f"({pct(summary['cagr_net_of_fees'])} vs {pct(summary['bench_cagr'])} a year) |",
        f"| Every rolling 3-year return positive | {summary['pass_rolling_3y_positive']} "
        f"(worst {pct(summary['min_rolling_3y_net'])}) |",
        "",
        "## Investor view",
        "",
        "| | Fund (after costs and fees) | Benchmark |",
        "|---|---|---|",
        f"| Growth of $10,000 | ${summary['growth_of_10k_net']:,.0f} "
        f"| ${summary['bench_growth_of_10k']:,.0f} |",
        f"| Return a year | {pct(summary['cagr_net_of_fees'])} | {pct(summary['bench_cagr'])} |",
        f"| Worst drawdown | {pct(summary['max_drawdown_net'])} "
        f"| {pct(summary['bench_max_drawdown'])} |",
        f"| Longest time below a previous peak | {summary['longest_underwater_months']} months | |",
        f"| Before fees (after costs) | {pct(summary['cagr_gross_of_fees'])} a year | |",
        f"| Excess return t-stat | {summary['excess_t_stat']:.2f} | |",
        "",
        "## Where the return went (compound, a year)",
        "",
        "| Step | A year |",
        "|---|---|",
        f"| Return before costs | {pct(summary['cagr_before_costs'])} |",
        *[
            f"| {label} | {pct(-summary[f'cost_{k}_a_year'])} |"
            for label, k in (("Brokerage", "brokerage"), ("Spread", "spread"), ("Impact", "impact"))
        ],
        f"| After costs | {pct(summary['cagr_gross_of_fees'])} |",
        f"| Management fee | "
        f"{pct(summary['cagr_after_mgmt_fee'] - summary['cagr_gross_of_fees'])} |",
        f"| Performance fee | "
        f"{pct(summary['cagr_net_of_fees'] - summary['cagr_after_mgmt_fee'])} |",
        f"| After fees | {pct(summary['cagr_net_of_fees'])} |",
        f"| Benchmark | {pct(summary['bench_cagr'])} |",
        f"| After fees minus benchmark | {pct(summary['excess_cagr_net'])} |",
        "",
        "Turnover a month by reason (sum of buys and sells): "
        + ", ".join(
            f"{k.replace('_', ' ')} {summary[f'avg_monthly_turnover_{k}']:.1%}"
            for k in TURNOVER_REASONS
        ),
        "",
        "## Risk",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Beta to benchmark (monthly, ex post) | {beta(p):.2f} |",
        f"| Tracking error | {summary['tracking_error']:.1%} |",
        f"| Volatility (after fees) | {summary['ann_vol_net']:.1%} |",
        f"| Average names / cash / top-5 weight | {summary['avg_names']:.1f} / "
        f"{summary['avg_cash']:.1%} / {summary['avg_top5']:.1%} |",
        f"| Turnover (sum of buys and sells) a month | {summary['avg_monthly_turnover']:.1%} |",
        f"| Trading costs a year | {summary['avg_monthly_cost'] * 12:.1%} |",
        f"| Stop-loss reviews triggered / sold | {summary['stop_triggers']} / "
        f"{summary['stop_sales']} |",
        f"| Best-ideas test before the test period (top 5 minus ranks 6-20) | "
        f"{summary['best_ideas']['mean_monthly_diff']:+.2%} a month, "
        f"t = {summary['best_ideas']['t_stat']:.2f} -> "
        f"{'tiered' if summary['tiered'] else 'equal'} weights |",
        "",
        "Liquidity now (share of fund saleable at 20% of daily volume): "
        + ", ".join(f"{k}: {v:.0%}" for k, v in liq.items()),
        "",
        "Style exposures (z-scores, 0 = average eligible stock; average over the test / latest):",
        "",
        "| Style | Average | Latest |",
        "|---|---|---|",
        *[f"| {c} | {styles[c].mean():+.2f} | {styles[c].iloc[-1]:+.2f} |" for c in styles.columns],
        "",
        "Sector weights (latest book):",
        "",
        *[
            f"- {sec}: {w:.1%}"
            for sec, w in sectors.iloc[-1].sort_values(ascending=False).items()
            if w > 0
        ],
        "",
        "## Live book (decided at the last review, to trade next day)",
        "",
        "| Rank | Code | Name | Sector | Weight | Days to exit | Strongest factors (z) |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| {r.rank:.0f} | {r.symbol} | {r.name} | {r.sector} | {r.weight:.1%} "
            f"| {r.days_to_exit:.1f} | {getattr(r, 'strongest_factors_z', '')} |"
            for r in live.itertuples()
        ],
    ]
    path = out / "fund_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
