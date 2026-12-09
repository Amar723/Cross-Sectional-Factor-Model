"""Typer CLI for the cross-sectional factor model.

Sub-commands:

* ``csfm ingest universe``      -- coverage universe (every listing + sector) from the master
* ``csfm ingest asx-master``    -- ASX security master from EODHD
* ``csfm ingest asx-prices``    -- ASX daily prices from EODHD (incl. delisted)
* ``csfm ingest asx-fundamentals`` -- ASX statements with report dates from EODHD
* ``csfm ingest asx-files``     -- import ASX prices / master / fundamentals from vendor CSVs
* ``csfm universe build``       -- point-in-time "outside the ASX 100" eligibility
* ``csfm data audit``           -- QSM-2 acceptance checks on the ingested ASX data
* ``csfm features build``       -- compute the ~70 alpha factors
* ``csfm train lgbm``           -- train LightGBM LambdaRank model
* ``csfm train tft``            -- train Temporal Fusion Transformer
* ``csfm backtest``             -- backtest the out-of-sample scores (default: long-only top 20)
* ``csfm fund``                 -- simulate the pre-registered fund (docs/fund_rules.md)
* ``csfm report``               -- render HTML + markdown reports
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from .config import get_settings, load_settings
from .logging_setup import get_logger, setup_logging

app = typer.Typer(
    name="csfm",
    help="Cross-Sectional Factor Model — ASX small-cap stock ranker.",
    add_completion=False,
    no_args_is_help=True,
)

ingest_app = typer.Typer(help="Data ingestion sub-commands.", no_args_is_help=True)
features_app = typer.Typer(help="Factor computation.", no_args_is_help=True)
train_app = typer.Typer(help="Model training.", no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
universe_app = typer.Typer(help="Point-in-time ASX universe.", no_args_is_help=True)
data_app = typer.Typer(help="Data quality checks.", no_args_is_help=True)
app.add_typer(universe_app, name="universe")
app.add_typer(data_app, name="data")

console = Console()
log = get_logger(__name__)


@app.callback()
def _root(
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config file."),
    log_level: str = typer.Option("INFO", "--log-level", help="DEBUG/INFO/WARNING/ERROR."),
) -> None:
    if config is not None:
        from . import config as cfg_module

        cfg_module.get_settings.cache_clear()
        setattr(cfg_module, "load_settings", lambda path=None, _p=config: load_settings(_p))  # noqa: B010
    setup_logging(log_level)


@app.command("info")
def info() -> None:
    """Show resolved configuration and key paths."""
    s = get_settings()
    console.print("[bold]Cross-Sectional Factor Model[/bold]")
    console.print(f"  Project root: {s.project_root}")
    console.print(
        f"  Universe: {s.universe.name} ({s.universe.currency}) "
        f"({s.universe.start_date} -> {s.universe.end_date}), benchmark {s.universe.benchmark_symbol}"
    )
    console.print(f"  Train: {s.splits.train_start} -> {s.splits.train_end}")
    console.print(f"  Test:  {s.splits.test_start} -> {s.splits.test_end}")
    console.print(f"  Data dir: {s.data.root_dir}")


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


@ingest_app.command("universe")
def ingest_universe(
    refresh: bool = typer.Option(False, help="Unused; the table is always rebuilt."),
) -> None:
    """Build the coverage universe table (every listing + sector) from the security master."""
    from .data.universe import build_universe

    s = get_settings()
    listings = build_universe(s, refresh=refresh)
    console.print(f"[green]Universe built:[/green] {len(listings):,} symbol intervals")


@ingest_app.command("asx-master")
def ingest_asx_master() -> None:
    """Active + delisted ASX symbol lists from EODHD -> security master."""
    from .data.asx.ingest import ingest_master_eodhd

    n = ingest_master_eodhd(get_settings())
    console.print(f"[green]Security master:[/green] {n} symbols")


@ingest_app.command("asx-prices")
def ingest_asx_prices(
    start: str | None = typer.Option(None, help="Override universe.start_date."),
    end: str | None = typer.Option(None, help="Override universe.end_date."),
    limit: int | None = typer.Option(None, help="Limit number of tickers (smoke test)."),
) -> None:
    """Daily ASX prices from EODHD for every master symbol, delisted included."""
    from .data.asx.ingest import ingest_prices_eodhd

    n = ingest_prices_eodhd(get_settings(), limit=limit, start=start, end=end)
    console.print(f"[green]Prices ingested:[/green] {n} tickers")


@ingest_app.command("asx-fundamentals")
def ingest_asx_fundamentals(
    limit: int | None = typer.Option(None, help="Limit number of tickers (smoke test)."),
) -> None:
    """ASX statements (with filing dates), share counts and sectors from EODHD."""
    from .data.asx.ingest import ingest_fundamentals_eodhd

    stats = ingest_fundamentals_eodhd(get_settings(), limit=limit)
    console.print(f"[green]Fundamentals ingested:[/green] {stats}")


@ingest_app.command("asx-files")
def ingest_asx_files(
    prices: Path | None = typer.Option(None, help="CSV file or folder of per-symbol CSVs."),
    master: Path | None = typer.Option(None, help="Security master CSV."),
    fundamentals: Path | None = typer.Option(None, help="Wide fundamentals CSV (see schema.py)."),
    column_map: list[str] = typer.Option(
        [], "--map", help="Vendor header mapping, e.g. --map 'Unadjusted Close=close'."
    ),
) -> None:
    """Import vendor exports (Norgate / SIRCA / DatAnalysis / any CSV) into the stores."""
    from .data.asx import ingest as ing
    from .data.asx.files import parse_column_map

    s = get_settings()
    cmap = parse_column_map(column_map)
    if not any((prices, master, fundamentals)):
        raise typer.BadParameter("Give at least one of --prices, --master, --fundamentals.")
    try:
        if master:
            n = ing.ingest_master_files(s, master, cmap)
            console.print(f"[green]Master:[/green] {n} symbols")
        if prices:
            n = ing.ingest_prices_files(s, prices, cmap)
            console.print(f"[green]Prices:[/green] {n} tickers")
        if fundamentals:
            stats = ing.ingest_fundamentals_files(s, fundamentals, cmap)
            console.print(f"[green]Fundamentals:[/green] {stats}")
    except ValueError as e:  # a vendor-header problem, not a crash
        raise typer.BadParameter(str(e)) from e


# ---------------------------------------------------------------------------
# universe / data quality (ASX)
# ---------------------------------------------------------------------------


@universe_app.command("build")
def universe_build() -> None:
    """Rebuild point-in-time eligibility at every rebalance date and log the counts."""
    from .data.asx.universe import build_asx_eligibility, eligibility_counts

    s = get_settings()
    elig = build_asx_eligibility(s)
    counts = eligibility_counts(elig)
    if counts.empty:
        console.print("[red]No eligibility rows produced.[/red]")
        raise typer.Exit(1)
    last = counts.iloc[-1]
    console.print(
        f"[green]Eligibility built:[/green] {len(counts)} rebalance dates; eligible per date "
        f"min {counts['eligible'].min()}, median {int(counts['eligible'].median())}, "
        f"max {counts['eligible'].max()}; latest {last['date'].date()}: {last['eligible']} of "
        f"{last['listed']} listed ({last['in_asx100_proxy']} in the ASX 100 proxy). "
        f"Counts -> {s.data.universe_counts_path}"
    )


@data_app.command("audit")
def data_audit() -> None:
    """QSM-2 checks: history, survivorship, delisting spot check, report dates, benchmark."""
    from rich.table import Table

    from .data.asx.audit import run_audit, write_report

    s = get_settings()
    checks = run_audit(s)
    table = Table("check", "status", "detail", show_lines=True)
    colour = {"pass": "green", "warn": "yellow", "fail": "red"}
    for c in checks:
        table.add_row(c.name, f"[{colour[c.status]}]{c.status}[/]", c.detail)
    console.print(table)
    console.print(f"Report -> {write_report(s, checks)}")
    if any(c.status == "fail" for c in checks):
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


@features_app.command("build")
def features_build(
    groups: str = typer.Option(
        "price,fundamental",
        help="Comma-separated factor groups to build.",
    ),
) -> None:
    """Compute and persist all alpha factors to ``data/features/``."""
    from .factors.pipeline import build_features

    s = get_settings()
    selected = [g.strip() for g in groups.split(",") if g.strip()]
    n = build_features(s, groups=selected)
    console.print(f"[green]Features built:[/green] {n} factor columns")


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


@train_app.command("lgbm")
def train_lgbm(
    optuna: bool = typer.Option(False, "--optuna", help="Run Optuna HPO across purged folds."),
    run_id: str = typer.Option("default", help="Run identifier for outputs."),
) -> None:
    """Train LightGBM LambdaRank with purged k-fold CV."""
    from .ml.lgbm_ranker import train_lgbm as _train

    s = get_settings()
    summary = _train(s, run_id=run_id, optuna=optuna)
    console.print(f"[green]LightGBM trained:[/green] {summary}")


@train_app.command("composite")
def train_composite(run_id: str = typer.Option("default")) -> None:
    """Choose a few signals on pre-test data (rule in csfm/ml/composite.py), freeze, score."""
    from .ml.composite import train_composite as _train

    out = _train(get_settings(), run_id)
    console.print(
        f"[green]Composite:[/green] {out['signals']}; test IC {out['test_ic_mean']:+.3f} "
        f"(t {out['test_ic_t_nw']:.2f}, {out['test_months']} months)"
    )


@train_app.command("tft")
def train_tft(run_id: str = typer.Option("default")) -> None:
    """Train the Temporal Fusion Transformer (requires the ``torch`` extra)."""
    try:
        from .ml.tft import train_tft as _train
    except ImportError as e:  # pragma: no cover
        raise typer.BadParameter(
            "PyTorch not installed. Install with `pip install -e '.[torch]'`."
        ) from e
    s = get_settings()
    summary = _train(s, run_id=run_id)
    console.print(f"[green]TFT trained:[/green] {summary}")


# ---------------------------------------------------------------------------
# ensemble / backtest / report
# ---------------------------------------------------------------------------


@app.command("ensemble")
def ensemble(run_id: str = typer.Option("default")) -> None:
    """Combine LightGBM + TFT scores via per-date z-score ensemble."""
    from .ml.ensemble import combine_runs

    s = get_settings()
    out = combine_runs(s, run_id=run_id)
    console.print(f"[green]Ensemble:[/green] {out}")


@app.command("backtest")
def backtest(
    run_id: str = typer.Option("default"),
    optimizer: str = typer.Option(
        "top_n", help="top_n (long-only top portfolio.top_n) | decile | cvxpy (long-short)"
    ),
) -> None:
    """Backtest the stored out-of-sample scores against the benchmark."""
    from .portfolio.backtest import run_backtest

    if optimizer not in ("top_n", "decile", "cvxpy"):
        raise typer.BadParameter("optimizer must be top_n, decile or cvxpy")
    s = get_settings()
    summary = run_backtest(s, run_id=run_id, optimizer=optimizer)  # type: ignore[arg-type]
    console.print(f"[green]Backtest complete:[/green] {summary}")


@app.command("fund")
def fund(
    run_id: str = typer.Option("default", help="Run whose out-of-sample scores to use."),
    cost_multiplier: float | None = typer.Option(None, help="Scale every cost (e.g. 2)."),
    tag: str = typer.Option("fund", help="Output folder under runs/<run_id>/."),
    model: str = typer.Option("composite", help="composite | lgbm"),
) -> None:
    """Simulate the pre-registered fund (docs/fund_rules.md) and write its results."""
    from .portfolio.fund import run_fund

    out = run_fund(get_settings(), run_id, cost_multiplier=cost_multiplier, tag=tag, model=model)
    verdict = "PASS" if out["pass"] else "FAIL"
    console.print(
        f"[bold]{verdict}[/bold]  net {out['cagr_net_of_fees']:+.1%}/yr vs benchmark "
        f"{out['bench_cagr']:+.1%}/yr; min rolling 3y {out['min_rolling_3y_net']:+.1%}; "
        f"turnover {out['avg_monthly_turnover']:.0%}/month -> runs/{run_id}/{tag}"
    )


@app.command("fund-explorers")
def fund_explorers(
    run_id: str = typer.Option(..., help="Run without explorers."),
    explorers_run_id: str = typer.Option(..., help="Run with explorers."),
    explorers_features_dir: str = typer.Option(
        "data/features_explorers", help="Features (and eligibility) folder of the explorer run."
    ),
    model: str = typer.Option("composite", help="composite | lgbm"),
) -> None:
    """Explorer decision on the pre-test window (docs/fund_rules.md, "Explorers")."""
    import json

    from .portfolio.fund import choose_explorers, load_scores

    s = get_settings()
    s_exp = s.model_copy(deep=True)
    s_exp.data.features_dir = str((s.project_root / explorers_features_dir).resolve())
    out = choose_explorers(
        (s, load_scores(s, run_id, model)),
        (s_exp, load_scores(s_exp, explorers_run_id, model)),
        s.fund,
    )
    path = Path(s.project_root) / "runs" / explorers_run_id / "explorer_decision.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    console.print(
        f"[bold]{'INCLUDE' if out['include'] else 'EXCLUDE'} explorers[/bold]  "
        f"{out['window'][0]} to {out['window'][1]}, after costs and fees: with "
        f"{out['with']['cagr_net_of_fees']:+.1%}/yr, without "
        f"{out['without']['cagr_net_of_fees']:+.1%}/yr -> {path.relative_to(s.project_root)}"
    )


@app.command("fund-check")
def fund_check(
    run_id: str = typer.Option("default", help="Run whose out-of-sample scores to use."),
    model: str = typer.Option("composite", help="composite | lgbm"),
    n: int = typer.Option(200, help="Number of random-score funds."),
    vol_test: bool = typer.Option(
        False, "--vol-test", help='The "Volatility test" instead (composite runs only).'
    ),
) -> None:
    """Random-score funds and the capacity curve (docs/fund_rules.md, "Random-score test")."""
    from .portfolio.fund_check import run_check, volatility_scores

    s = get_settings()
    vol = volatility_scores(s, run_id) if vol_test else {}
    jobs: list = [(f"check_{k}", v) for k, v in vol.items()] or [(None, None)]
    for tag, scores in jobs:
        out = run_check(s, run_id, model, n=n, scores=scores, tag=tag)
        real, share = out["real"], out["share_of_random_below_real"]
        console.print(
            f"[bold]{'MODEL ADDS VALUE' if out['model_adds_value'] else 'NO EVIDENCE OF SKILL'}"
            f"[/bold]  before costs {real['cagr_before_costs']:+.1%}/yr beats "
            f"{share['cagr_before_costs']:.0%} of {out['n_random']} random funds (median "
            f"{out['random_median']['cagr_before_costs']:+.1%}); rho {out['rho']:.2f}; turnover "
            f"{real['avg_monthly_turnover']:.0%} vs random "
            f"{out['random_median']['avg_monthly_turnover']:.0%}/month -> {out['out_dir']}"
        )


@app.command("screen")
def screen(
    top: int = typer.Option(20), out: Path = typer.Option(Path("runs/datt_screen.csv"))
) -> None:
    """Hindsight Datt-style screen on the latest date. Illustrative only: never backtested."""
    from .ml.composite import datt_screen

    table = datt_screen(get_settings(), top=top)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    console.print(
        f"[yellow]Illustrative (factors chosen with hindsight):[/yellow] {len(table)} names -> {out}"
    )


@app.command("report")
def report(run_id: str = typer.Option("default")) -> None:
    """Render HTML tearsheet + markdown summary for a run."""
    from .eval.reports import render_report

    s = get_settings()
    out = render_report(s, run_id=run_id)
    console.print(f"[green]Report written:[/green] {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
