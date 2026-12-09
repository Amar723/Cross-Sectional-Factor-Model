"""Random-score funds and the capacity curve: "Random-score test" in ``docs/fund_rules.md``.

Random scores keep the model's month-to-month persistence, so random funds trade about as
much as the real one. Everything else (universe, prices, rules, costs, benchmark, cash) is
the real fund's :class:`Market`, built once.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from ..config import Settings
from ..logging_setup import get_logger
from .fund import (
    COST_PARTS,
    build_market,
    calibrate_expected_returns,
    choose_weighting,
    load_scores,
    pre_test_market,
    simulate,
    smoothed_ranks,
    summarise,
)

log = get_logger(__name__)

MEASURES = ("cagr_before_costs", "cagr_gross_of_fees", "cagr_net_of_fees", "excess_cagr_net")
NAVS = (10e6, 25e6, 50e6, 100e6, 250e6)
PASS_SHARE = 0.95  # pre-registered: beat at least 95% of random funds before costs
CAPACITY_COLS = (
    *MEASURES,
    "avg_monthly_turnover",
    "avg_monthly_cost",
    *(f"{k}_a_year" for k in COST_PARTS),
    "avg_cash",
    "avg_names",
)

BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def score_persistence(scores: pd.Series) -> float:
    """Average month-to-month rank correlation of raw scores, stocks scored in both months."""
    wide = scores.unstack("symbol").sort_index()  # noqa: PD010
    cors = [wide.iloc[i].corr(wide.iloc[i - 1], method="spearman") for i in range(1, len(wide))]
    return float(np.nanmean(cors))


def random_scores(scores: pd.Series, rho: float, seed: int) -> pd.Series:
    """Per-stock AR(1) random scores with persistence ``rho``, only where the model scored."""
    wide = scores.unstack("symbol").sort_index()  # noqa: PD010
    z = np.random.default_rng(seed).standard_normal(wide.shape)
    for t in range(1, len(z)):
        z[t] = rho * z[t - 1] + np.sqrt(1.0 - rho**2) * z[t]
    rand = pd.DataFrame(z, index=wide.index, columns=wide.columns).where(wide.notna())
    return cast(pd.Series, rand.stack()).dropna()  # noqa: PD013


def residualise(y: pd.Series, x: pd.Series) -> pd.Series:
    """Per-date least-squares residual of ``y`` on ``x`` (with intercept), where both exist."""
    xy = pd.concat({"y": y, "x": x}, axis=1).dropna()
    by = xy.groupby(level="date")
    xc, yc = xy["x"] - by["x"].transform("mean"), xy["y"] - by["y"].transform("mean")
    b = (xc * yc).groupby(level="date").transform("sum") / (xc**2).groupby(level="date").transform(
        "sum"
    )
    return (yc - b.fillna(0.0) * xc).rename("score")


def volatility_scores(s: Settings, run_id: str) -> dict[str, pd.Series]:
    """The two scores of the "Volatility test" in ``docs/fund_rules.md``, on the composite's rows."""
    from ..factors.pipeline import load_features

    rows = load_scores(s, run_id, "composite").index
    x = load_features(s)[["gap_size", "vol_60d"]].reindex(rows)
    return {
        "vol_only": x["vol_60d"].dropna().rename("score"),
        "gap_net_vol": residualise(x["gap_size"], x["vol_60d"]),
    }


def run_check(
    s: Settings,
    run_id: str,
    model: str,
    n: int = 200,
    scores: pd.Series | None = None,
    tag: str | None = None,
) -> dict:
    """Real fund vs ``n`` random-score funds, and the real fund at each size in ``NAVS``.

    ``scores`` replaces the model's (the volatility test); ``tag`` names the output folder.
    """
    f = s.fund
    scores = load_scores(s, run_id, model) if scores is None else scores
    m = build_market(s, scores)
    tiered, _ = choose_weighting(pre_test_market(s, scores), f)
    real = summarise(simulate(m, f, tiered).periods, f)
    rho = score_persistence(scores)

    rows = []
    for seed in range(n):
        rand = random_scores(scores, rho, seed)
        ranks = smoothed_ranks(rand, f.score_smoothing)
        # Each random fund calibrates its own forecasts; the model's would leak its ranking.
        expected, _ = calibrate_expected_returns(
            rand, pd.DataFrame(), s, realised=m.extras["calibration_returns"]
        )
        rm = replace(
            m,
            ranks=ranks.reindex(m.reviews),
            expected_return=None if expected is None else expected.reindex(m.reviews),
        )
        sm = summarise(simulate(rm, f, tiered).periods, f)
        rows.append({"seed": seed, **{k: sm[k] for k in (*MEASURES, "avg_monthly_turnover")}})
        if (seed + 1) % 25 == 0:
            log.info("Random-score funds: %d/%d", seed + 1, n)
    placebo = pd.DataFrame(rows)

    cap_rows = []
    for nav in NAVS:
        fn = f.model_copy(update={"nav": nav})
        sm = summarise(simulate(m, fn, tiered).periods, fn)
        cap_rows.append({"nav": nav, **{k: sm[k] for k in CAPACITY_COLS}})
    capacity = pd.DataFrame(cap_rows)

    share_below = {k: float((placebo[k] < real[k]).mean()) for k in MEASURES}
    summary = {
        "run_id": run_id,
        "model": model,
        "tiered": tiered,
        "n_random": n,
        "rho": rho,
        "real": {k: real[k] for k in (*MEASURES, "avg_monthly_turnover")},
        "random_median": placebo.drop(columns="seed").median().to_dict(),
        "random_95th": placebo.drop(columns="seed").quantile(PASS_SHARE).to_dict(),
        "share_of_random_below_real": share_below,
        "model_adds_value": share_below["cagr_before_costs"] >= PASS_SHARE,
    }
    out = Path(s.project_root) / "runs" / run_id / (tag or f"check_{model}")
    summary["out_dir"] = str(out.relative_to(s.project_root))
    out.mkdir(parents=True, exist_ok=True)
    placebo.to_csv(out / "placebo.csv", index=False)
    capacity.to_csv(out / "capacity.csv", index=False)
    (out / "check_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    plot_placebo(placebo, real["cagr_before_costs"], out / "placebo.png")
    plot_capacity(capacity, f.nav, out / "capacity.png")
    log.info("Fund check %s/%s: %s", run_id, model, json.dumps(summary, default=str))
    return summary


def _axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_placebo(placebo: pd.DataFrame, real: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    x = placebo["cagr_before_costs"] * 100
    p95 = float(np.quantile(x, PASS_SHARE))
    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=200)
    counts, _, _ = ax.hist(x, bins=25, color=BLUE, edgecolor="white", linewidth=1.0)
    top = float(np.max(counts)) * 1.35  # headroom so the labels sit above every bar
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    # The line further right gets its label on its right, the other on its left: no overlap.
    real_right = real * 100 >= p95
    for xv, text, colour, style, weight, right in (
        (p95, f"95th percentile {p95:+.1f}%\n(bar to pass)", INK_2, "--", "normal", not real_right),
        (real * 100, f"This fund\n{real * 100:+.1f}%", INK, "-", "bold", real_right),
    ):
        ax.axvline(xv, color=colour, linestyle=style, linewidth=2 if style == "-" else 1.5)
        ax.annotate(
            text,
            (xv, top * 0.97),
            xytext=(5 if right else -5, 0),
            textcoords="offset points",
            color=colour,
            fontsize=8,
            va="top",
            ha="left" if right else "right",
            fontweight=weight,
        )
    _axes(ax)
    ax.set_xlabel("Return a year before costs, %", color=INK)
    ax.set_ylabel("Random-score funds", color=INK)
    ax.set_title(
        f"This fund vs {len(x)} random-score funds under the same rules",
        color=INK,
        fontsize=10,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_capacity(capacity: pd.DataFrame, nav: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = capacity["nav"] / 1e6, capacity["excess_cagr_net"] * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=200)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.plot(
        x,
        y,
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    for xi, yi in zip(x, y, strict=True):
        if xi in (x.iloc[0], nav / 1e6, x.iloc[-1]):
            ax.annotate(
                f"{yi:+.1f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8,
                color=INK,
            )
    ax.set_xscale("log")
    ax.set_xticks(x, [f"A${v:g}m" for v in x])
    ax.minorticks_off()
    _axes(ax)
    ax.set_xlabel("Fund size", color=INK)
    ax.set_ylabel("% a year", color=INK)
    ax.set_title(
        "Return after fees minus benchmark, by fund size", color=INK, fontsize=10, loc="left"
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
