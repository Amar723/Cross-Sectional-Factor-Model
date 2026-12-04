"""Cross-sectional factor pipeline: winsorize, neutralise, z-score, persist.

The orchestrator :func:`build_features` is what the ``csfm features build``
CLI calls. It loads prices + (optionally) the fundamentals parquet
directories, computes raw factors, applies the configured
neutralisation pipeline, and writes the resulting daily feature matrix
to ``data/features/factors``.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from ..config import Settings
from ..data.asx.universe import eligible_mask, load_eligibility, pit_market_cap
from ..data.store import ensure_dirs, load_prices, read_parquet_dataset, write_parquet_partitioned
from ..data.universe import build_universe
from ..logging_setup import get_logger
from .fundamental import FUNDAMENTAL_FACTORS, compute_fundamental_factors
from .price import PRICE_FACTORS, compute_price_factors

log = get_logger(__name__)

ALL_FACTORS = PRICE_FACTORS + FUNDAMENTAL_FACTORS


# ---------------------------------------------------------------------------
# neutralisation primitives
# ---------------------------------------------------------------------------


def winsorize_per_date(
    df: pd.DataFrame,
    cols: list[str],
    pct: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Clip extremes per date to the [pct_low, pct_high] cross-sectional quantiles."""
    lo, hi = pct
    out = df.copy()

    def clip_group(g: pd.DataFrame) -> pd.DataFrame:
        q = g[cols].quantile([lo, hi])
        return g[cols].clip(lower=q.iloc[0], upper=q.iloc[1], axis=1)

    out[cols] = out.groupby(level="date", group_keys=False).apply(clip_group)
    return out


def zscore_per_date(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Cross-sectional z-score per date."""
    out = df.copy()
    grp = out.groupby(level="date")[cols]
    out[cols] = (out[cols] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)
    return out


def sector_neutralize(
    df: pd.DataFrame, cols: list[str], sector_col: str = "sector"
) -> pd.DataFrame:
    """Demean each factor by its per-(date, sector) mean."""
    if sector_col not in df.columns:
        return df
    out = df.copy()
    grp = out.groupby([df.index.get_level_values("date"), out[sector_col]])[cols]
    out[cols] = out[cols] - grp.transform("mean")
    return out


def mcap_neutralize(
    df: pd.DataFrame,
    cols: list[str],
    log_mcap_col: str = "log_mcap",
) -> pd.DataFrame:
    """Residualise factors on log-mcap per date via OLS."""
    if log_mcap_col not in df.columns:
        return df
    out = df.copy()

    def resid(g: pd.DataFrame) -> pd.DataFrame:
        x = g[log_mcap_col].to_numpy()
        if np.isnan(x).all():
            return g[cols]
        x_centered = x - np.nanmean(x)
        denom = float(np.nansum(x_centered**2))
        if denom <= 0:
            return g[cols]
        out_block = g[cols].copy()
        for c in cols:
            y = g[c].to_numpy()
            mask = ~np.isnan(y) & ~np.isnan(x_centered)
            if mask.sum() < 5:
                continue
            beta = float(np.nansum(x_centered[mask] * y[mask]) / denom)
            out_block[c] = y - beta * x_centered
        return out_block

    out[cols] = out.groupby(level="date", group_keys=False).apply(resid)
    return out


def fillna_neutral(df: pd.DataFrame, cols: list[str], value: float = 0.0) -> pd.DataFrame:
    out = df.copy()
    out[cols] = out[cols].fillna(value)
    return out


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------


def build_features(s: Settings, groups: list[str] | None = None) -> int:
    """Compute and persist the configured factor groups.

    Returns the number of factor columns written.
    """
    ensure_dirs(s)
    groups = groups or ["price", "fundamental"]
    prices = load_prices(s)
    if prices.empty:
        raise RuntimeError("No prices in store -- run `csfm ingest asx-prices` first.")
    prices = prices.copy()
    prices["symbol"] = prices["symbol"].astype(str)
    log.info("Loaded prices: %d rows, %d symbols", len(prices), prices["symbol"].nunique())

    universe = build_universe(s, refresh=False)
    sectors = universe.set_index("symbol")["sector"].to_dict()

    factors: pd.DataFrame | None = None
    used_cols: list[str] = []

    if "price" in groups:
        log.info("Computing price factors (%d)", len(PRICE_FACTORS))
        pf = compute_price_factors(prices, benchmark_symbol=s.universe.benchmark_symbol)
        factors = pf if factors is None else factors.join(pf, how="outer")
        used_cols += PRICE_FACTORS

    if "fundamental" in groups:
        ff = _load_fundamentals_and_compute(s, prices)
        if ff is not None:
            factors = ff if factors is None else factors.join(ff, how="outer")
            used_cols += FUNDAMENTAL_FACTORS
        else:
            log.info("No fundamentals on disk; skipping (run `csfm ingest asx-fundamentals`).")

    if factors is None or factors.empty:
        raise RuntimeError("No factors produced (no inputs available).")

    # Attach sector + log_mcap for neutralisation.
    factors = factors.reset_index()
    factors["symbol"] = factors["symbol"].astype(str)
    factors["sector"] = factors["symbol"].map(sectors).fillna("Unknown")
    log_mcap = _log_mcap(s)
    if not log_mcap.empty:
        log_mcap = log_mcap.copy()
        log_mcap["symbol"] = log_mcap["symbol"].astype(str)
        factors = factors.merge(log_mcap, on=["date", "symbol"], how="left")
    else:
        factors["log_mcap"] = np.nan
    factors = factors.set_index(["date", "symbol"])

    # Restrict the cross-section to the point-in-time investable set *before*
    # winsorising / neutralising / z-scoring, so those statistics describe the names
    # we could actually hold rather than the whole exchange.
    if s.universe.pit.apply_to_features:
        elig = load_eligibility(s)
        if elig.empty:
            raise RuntimeError(
                "No eligibility table -- run `csfm universe build` first "
                "(or set universe.pit.apply_to_features: false)."
            )
        keep = eligible_mask(cast(pd.MultiIndex, factors.index), elig)
        log.info("Eligibility filter: %d of %d feature rows kept", int(keep.sum()), len(keep))
        factors = factors[keep]
        if factors.empty:
            raise RuntimeError("No feature rows are eligible; check `csfm universe build` output.")

    # Pipeline: winsorize -> sector-neutralize -> mcap-neutralize -> z-score -> fill.
    factors = winsorize_per_date(factors, used_cols, pct=s.factors.winsorize_pct)
    if s.factors.sector_neutralize:
        factors = sector_neutralize(factors, used_cols)
    if s.factors.mcap_neutralize:
        factors = mcap_neutralize(factors, used_cols)
    if s.factors.zscore_per_date:
        factors = zscore_per_date(factors, used_cols)
    if s.factors.fillna_neutral:
        factors = fillna_neutral(factors, used_cols)

    persist_features(s, factors)
    return len(used_cols)


def persist_features(s: Settings, factors: pd.DataFrame) -> Path:
    """Write the factors panel to ``data/features/factors`` partitioned by year."""
    long = factors.reset_index()
    long["year"] = long["date"].dt.year
    out_dir = Path(s.data.features_dir) / "factors"
    write_parquet_partitioned(long, out_dir, partition_cols=["year"])
    log.info("Wrote features: %d rows, %d cols -> %s", len(long), long.shape[1], out_dir)
    return out_dir


def load_features(s: Settings) -> pd.DataFrame:
    feats = read_parquet_dataset(Path(s.data.features_dir) / "factors")
    if feats.empty:
        return feats
    feats["date"] = pd.to_datetime(feats["date"])
    feats["symbol"] = feats["symbol"].astype(str)
    return feats.set_index(["date", "symbol"]).sort_index()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load_fundamentals_and_compute(s: Settings, prices: pd.DataFrame) -> pd.DataFrame | None:
    base = Path(s.data.fundamentals_dir)
    if not any(base.rglob("*.parquet")):
        return None
    overview = read_parquet_dataset(base / "overview")
    income = read_parquet_dataset(base / "income")
    balance = read_parquet_dataset(base / "balance")
    cashflow = read_parquet_dataset(base / "cashflow")
    earnings = read_parquet_dataset(base / "earnings")
    # A published-share-count series (ASX path) gives a market cap that never looks ahead.
    shares = read_parquet_dataset(base / "shares")
    mcap_daily = pit_market_cap(prices, shares, s) if not shares.empty else None
    return compute_fundamental_factors(
        s, overview, income, balance, cashflow, earnings, prices, mcap_daily=mcap_daily
    )


def _log_mcap(s: Settings) -> pd.DataFrame:
    """Daily log market cap from published share counts (no look-ahead); empty without them."""
    shares = read_parquet_dataset(Path(s.data.fundamentals_dir) / "shares")
    if shares.empty:
        return pd.DataFrame(columns=["date", "symbol", "log_mcap"])
    prices = load_prices(s)
    if prices.empty:
        return pd.DataFrame(columns=["date", "symbol", "log_mcap"])
    prices = prices.copy()
    prices["symbol"] = prices["symbol"].astype(str)
    mc = pit_market_cap(prices, shares, s)
    mc["log_mcap"] = np.log(mc["mcap"].where(mc["mcap"] > 0))
    return mc[["date", "symbol", "log_mcap"]]
