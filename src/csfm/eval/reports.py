"""Run-level reporting: HTML tearsheet (quantstats) + markdown summary.

Reads from ``runs/<run_id>/`` and writes its outputs back into the same
directory: ``report.html`` (quantstats tearsheet) and ``report.md`` (a
self-contained markdown summary with all the key metrics tables).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..data.store import load_prices
from ..logging_setup import get_logger
from ..ml.ensemble import load_ensemble_scores
from ..ml.labels import compute_forward_returns
from ..ml.lgbm_ranker import load_lgbm_scores
from .metrics import annualised, decile_spread, hit_rate, turnover_stats

log = get_logger(__name__)


def _run_dir(s: Settings, run_id: str) -> Path:
    p = Path(s.project_root) / "runs" / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_pnl(out: Path) -> pd.Series:
    f = out / "backtest_pnl.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    pnl = pd.read_parquet(f)
    pnl["date"] = pd.to_datetime(pnl["date"])
    return pnl.set_index("date")["net_pnl"]


def _load_weights(out: Path) -> pd.DataFrame:
    f = out / "backtest_weights.parquet"
    if not f.exists():
        return pd.DataFrame()
    weights = pd.read_parquet(f)
    weights["date"] = pd.to_datetime(weights["date"])
    return weights.set_index("date")


def _load_summary(out: Path) -> dict:
    f = out / "backtest_summary.json"
    if not f.exists():
        return {}
    return json.loads(f.read_text())


def _md_table(table: pd.DataFrame, max_rows: int = 50) -> str:
    if table.empty:
        return "_(no data)_\n"
    table = table.head(max_rows).copy()
    return table.to_markdown(floatfmt=".4f") + ("\n_..._\n" if len(table) >= max_rows else "\n")


def _render_quantstats(pnl: pd.Series, out: Path, benchmark: str | None = None) -> Path | None:
    if pnl.empty:
        return None
    try:
        import quantstats as qs
    except ImportError:
        log.warning("quantstats not installed; skipping HTML tearsheet.")
        return None
    qs.extend_pandas()
    daily = pnl.resample("B").sum().fillna(0.0)
    target = out / "report.html"
    try:
        qs.reports.html(daily, output=str(target), title="CSFM Long-Short Strategy")
    except Exception as e:
        log.warning("quantstats failed (%s); falling back to bare HTML.", e)
        target.write_text(f"<html><body><h1>PnL</h1><pre>{daily.describe()}</pre></body></html>")
    return target


def render_report(s: Settings, run_id: str = "default") -> Path:
    """Write HTML + markdown reports for a run."""
    out = _run_dir(s, run_id)
    pnl = _load_pnl(out)
    weights = _load_weights(out)
    summary = _load_summary(out)

    # Decile spread + IC: prefer ensemble, fall back to lgbm.
    scores = load_ensemble_scores(s, run_id)
    if scores.empty:
        scores = load_lgbm_scores(s, run_id)
    decile_table = pd.DataFrame()
    ic_summary: dict = {}
    if not scores.empty:
        prices = load_prices(s)
        if not prices.empty:
            fwd = compute_forward_returns(
                prices, s.label.forward_horizon_days, s.label.delisting_return
            )["fwd_ret"]
            decile_table = decile_spread(scores, fwd)
            ic_summary = {
                "hit_rate": hit_rate(scores, fwd),
                "n_dates": int(scores.groupby(level="date").ngroups),
            }

    # the backtest's own rebalance spacing, so report and summary annualise the same way
    ann = annualised(
        pnl,
        periods_per_year=float(summary.get("periods_per_year", 12.0)),
        rf=s.reporting.risk_free_rate,
    )
    turn = turnover_stats(weights)

    md_path = out / "report.md"
    md_path.write_text(_format_markdown(run_id, summary, ann, turn, ic_summary, decile_table))
    html = _render_quantstats(pnl, out, benchmark=s.reporting.benchmark)
    log.info("Report -> %s%s", md_path, f", {html}" if html else "")
    return md_path


def _format_markdown(
    run_id: str,
    summary: dict,
    ann: dict,
    turn: dict,
    ic_summary: dict,
    decile_table: pd.DataFrame,
) -> str:
    lines = [
        f"# CSFM run report -- `{run_id}`",
        "",
        "## Performance",
        "",
        f"- Annualised return: **{ann.get('ann_return', float('nan')):.2%}**",
        f"- Annualised vol: **{ann.get('ann_vol', float('nan')):.2%}**",
        f"- Sharpe: **{ann.get('sharpe', float('nan')):.2f}**",
        f"- Max drawdown: **{ann.get('max_drawdown', float('nan')):.2%}**",
        "",
        "## Backtest summary",
        "",
        "```json",
        json.dumps(summary, indent=2, default=str),
        "```",
        "",
        "## Turnover",
        "",
        f"- Avg turnover per rebalance: **{turn.get('avg_turnover', float('nan')):.3f}**",
        f"- Median turnover: **{turn.get('median_turnover', float('nan')):.3f}**",
        "",
        "## Information Coefficient",
        "",
        f"- Hit rate: **{ic_summary.get('hit_rate', float('nan')):.2%}**",
        f"- # dates: **{ic_summary.get('n_dates', 0)}**",
        "",
        "## Decile spread (top - bottom mean forward return)",
        "",
    ]
    if decile_table.empty:
        lines.append("_(no scores or no overlap with prices)_")
    else:
        spreads = decile_table[decile_table["decile"] == -1]
        agg = (
            spreads.groupby(spreads["date"].dt.year)["mean_ret"]
            .agg(["mean", "std", "count"])
            .rename(columns={"mean": "avg_spread", "std": "std_spread"})
        )
        lines.append(_md_table(agg))
    lines.append("")
    return "\n".join(lines)
