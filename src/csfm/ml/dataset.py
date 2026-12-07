"""Assemble the (X, y, dates, groups) tensors for ML training.

LightGBM's ``LGBMRanker`` requires ``group`` -- the count of samples per
query. For cross-sectional ranking, each date is a query and each symbol
on that date is a candidate. Group sizes are the per-date sample counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Settings
from ..data.universe import build_universe, expand_to_daily
from ..data.yfinance_client import load_prices
from ..factors.pipeline import load_features
from ..logging_setup import get_logger
from .labels import compute_labels

log = get_logger(__name__)


@dataclass
class TrainingDataset:
    X: pd.DataFrame  # (n_samples, n_features), index (date, symbol)
    y: pd.Series  # (n_samples,)
    dates: pd.DatetimeIndex  # (n_samples,) per-row date
    feature_cols: list[str]


def build_dataset(s: Settings, drop_benchmark: bool = True) -> TrainingDataset:
    """Join features with labels, drop NaN labels, and sort by date.

    Returns
    -------
    TrainingDataset
        Ready-to-train (X, y) with aligned date index.
    """
    feats = load_features(s)
    if feats.empty:
        raise RuntimeError("No features in store -- run `csfm features build` first.")
    prices = load_prices(s)
    labels = compute_labels(s, prices)

    feat_cols = [c for c in feats.columns if c not in ("year", "sector", "log_mcap")]
    df = feats[feat_cols].join(labels, how="inner").dropna(subset=["label"])

    if drop_benchmark and s.universe.benchmark_symbol in df.index.get_level_values("symbol"):
        df = df.drop(s.universe.benchmark_symbol, level="symbol")

    # Point-in-time universe: a row only counts if the stock was an index member that day
    # and liquid enough to trade (20d ADV known at t). No min-price filter: yfinance closes are
    # split-adjusted, so it would drop future big splitters (survivorship in reverse).
    cal = pd.DatetimeIndex(df.index.get_level_values("date").unique())
    members = expand_to_daily(build_universe(s), cal).set_index(["date", "symbol"]).index
    px = prices.assign(symbol=prices["symbol"].astype(str)).sort_values(["symbol", "date"])
    adv = (
        (px["close"] * px["volume"])
        .groupby(px["symbol"])
        .transform(lambda x: x.rolling(20, min_periods=5).mean())
    )
    liquid = px.loc[adv >= s.universe.min_adv_usd].set_index(["date", "symbol"]).index
    before = len(df)
    df = df[df.index.isin(members) & df.index.isin(liquid)]
    log.info("Universe filter kept %d/%d rows", len(df), before)

    df = df.sort_index(level=["date", "symbol"])
    X = df[feat_cols].astype(float)
    y = df["label"].astype(float)
    dates = pd.DatetimeIndex(df.index.get_level_values("date"))
    log.info(
        "Dataset: %d rows, %d features, %d unique dates", len(df), len(feat_cols), dates.nunique()
    )
    return TrainingDataset(X=X, y=y, dates=dates, feature_cols=feat_cols)


def group_sizes_per_date(dates: pd.DatetimeIndex) -> np.ndarray:
    """Per-query group sizes for LightGBM LGBMRanker.

    The dates **must already be sorted ascending and contiguous**.
    """
    if len(dates) == 0:
        return np.array([], dtype=np.int64)
    arr = pd.Series(dates).reset_index(drop=True)
    if not (arr.diff().dropna() >= pd.Timedelta(0)).all():
        raise ValueError("dates must be sorted ascending for group_sizes_per_date()")
    return arr.value_counts(sort=False).reindex(arr.unique()).to_numpy()


def split_train_test(
    ds: TrainingDataset,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> tuple[TrainingDataset, TrainingDataset]:
    """Sub-select train and test windows by date."""
    train_mask = (ds.dates >= train_start) & (ds.dates <= train_end)
    test_mask = (ds.dates >= test_start) & (ds.dates <= test_end)

    def slice_with_mask(mask):
        return TrainingDataset(
            X=ds.X.loc[mask],
            y=ds.y.loc[mask],
            dates=pd.DatetimeIndex(ds.dates[mask]),
            feature_cols=ds.feature_cols,
        )

    return slice_with_mask(train_mask), slice_with_mask(test_mask)
