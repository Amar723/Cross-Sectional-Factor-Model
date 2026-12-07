"""Typer CLI for the cross-sectional factor model.

Sub-commands:

* ``csfm ingest universe``      -- build the point-in-time universe
* ``csfm ingest prices``        -- yfinance OHLCV bulk download
* ``csfm ingest fundamentals``  -- Alpha Vantage fundamentals (subset)
* ``csfm ingest news``          -- Alpha Vantage news sentiment (subset)
* ``csfm ingest insider``       -- Alpha Vantage insider transactions (subset)
* ``csfm features build``       -- compute the ~70 alpha factors
* ``csfm train lgbm``           -- train LightGBM LambdaRank model
* ``csfm train tft``            -- train Temporal Fusion Transformer
* ``csfm backtest``             -- end-to-end backtest with CVXPY portfolio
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
    help="Cross-Sectional Factor Model — long-short dollar-neutral stock ranker.",
    add_completion=False,
    no_args_is_help=True,
)

ingest_app = typer.Typer(help="Data ingestion sub-commands.", no_args_is_help=True)
features_app = typer.Typer(help="Factor computation.", no_args_is_help=True)
train_app = typer.Typer(help="Model training.", no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")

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
        cfg_module.load_settings = lambda path=None, _p=config: load_settings(_p)  # type: ignore[assignment]
    setup_logging(log_level)


@app.command("info")
def info() -> None:
    """Show resolved configuration and key paths."""
    s = get_settings()
    console.print("[bold]Cross-Sectional Factor Model[/bold]")
    console.print(f"  Project root: {s.project_root}")
    console.print(
        f"  Universe: {s.universe.name} ({s.universe.start_date} -> {s.universe.end_date})"
    )
    console.print(f"  Train: {s.splits.train_start} -> {s.splits.train_end}")
    console.print(f"  Test:  {s.splits.test_start} -> {s.splits.test_end}")
    console.print(
        f"  AV throttle: {s.alpha_vantage.requests_per_minute}/min, {s.alpha_vantage.requests_per_day}/day"
    )
    console.print(f"  Data dir: {s.data.root_dir}")


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


@ingest_app.command("universe")
def ingest_universe(
    refresh: bool = typer.Option(False, help="Force re-download of constituent tables."),
) -> None:
    """Build the point-in-time Russell 3000 universe table."""
    from .data.universe import build_universe

    s = get_settings()
    df = build_universe(s, refresh=refresh)
    console.print(f"[green]Universe built:[/green] {len(df):,} (date, symbol) rows")


@ingest_app.command("prices")
def ingest_prices(
    start: str | None = typer.Option(None, help="Override universe.start_date."),
    end: str | None = typer.Option(None, help="Override universe.end_date."),
    limit: int | None = typer.Option(None, help="Limit number of tickers (smoke test)."),
) -> None:
    """Bulk-download daily OHLCV from yfinance for the universe."""
    from .data.yfinance_client import download_prices

    s = get_settings()
    n = download_prices(s, start=start, end=end, limit=limit)
    console.print(f"[green]Prices ingested:[/green] {n} tickers")


@ingest_app.command("fundamentals")
def ingest_fundamentals(
    source: str = typer.Option("edgar", help="edgar (free, point-in-time) | av (Alpha Vantage)."),
    n_calls: int | None = typer.Option(None, help="AV only: cap number of API calls this run."),
    limit: int | None = typer.Option(
        None, help="EDGAR only: limit number of tickers (smoke test)."
    ),
) -> None:
    """Pull quarterly income/balance/cashflow/earnings (SEC EDGAR by default)."""
    s = get_settings()
    if source == "edgar":
        from .data.edgar import ingest_edgar

        n = ingest_edgar(s, limit=limit)
        console.print(f"[green]EDGAR fundamentals written:[/green] {n} symbols")
        return
    if source != "av":
        raise typer.BadParameter("source must be 'edgar' or 'av'")
    from .data.alpha_vantage_client import ingest_fundamentals as _ingest

    n = _ingest(s, max_calls=n_calls)
    console.print(f"[green]Fundamentals API calls used:[/green] {n}")


@ingest_app.command("news")
def ingest_news(
    n_calls: int | None = typer.Option(None, help="Cap number of API calls this run."),
) -> None:
    """Pull NEWS_SENTIMENT for the AV subset."""
    from .data.alpha_vantage_client import ingest_news as _ingest

    s = get_settings()
    n = _ingest(s, max_calls=n_calls)
    console.print(f"[green]News API calls used:[/green] {n}")


@ingest_app.command("insider")
def ingest_insider(
    n_calls: int | None = typer.Option(None, help="Cap number of API calls this run."),
) -> None:
    """Pull INSIDER_TRANSACTIONS for the AV subset."""
    from .data.alpha_vantage_client import ingest_insider as _ingest

    s = get_settings()
    n = _ingest(s, max_calls=n_calls)
    console.print(f"[green]Insider API calls used:[/green] {n}")


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


@features_app.command("build")
def features_build(
    groups: str = typer.Option(
        "price,fundamental,sentiment",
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
    optimizer: str = typer.Option("decile", help="Portfolio construction: decile | cvxpy"),
) -> None:
    """End-to-end backtest using stored ensemble scores."""
    from .portfolio.backtest import run_backtest

    s = get_settings()
    summary = run_backtest(s, run_id=run_id, optimizer=optimizer)
    console.print(f"[green]Backtest complete:[/green] {summary}")


@app.command("report")
def report(run_id: str = typer.Option("default")) -> None:
    """Render HTML tearsheet + markdown summary for a run."""
    from .eval.reports import render_report

    s = get_settings()
    out = render_report(s, run_id=run_id)
    console.print(f"[green]Report written:[/green] {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
