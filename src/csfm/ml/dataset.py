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
from ..data.asx.universe import rebalance_dates
from ..data.store import load_prices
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
    """Join features with labels on rebalance dates (plus the latest date), sorted by date.

    Rows whose label is not known yet (the last horizon of data) are kept with a NaN
    label: they cannot be trained on, but they are scored, and they are the live book.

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
    panel = feats[feat_cols].join(labels, how="left")

    if drop_benchmark and s.universe.benchmark_symbol in panel.index.get_level_values("symbol"):
        panel = panel.drop(s.universe.benchmark_symbol, level="symbol")

    # One cross-section per rebalance date: daily rows with a months-long label are
    # near-duplicates that would only inflate the sample and the overlap.
    on_dates = pd.DatetimeIndex(panel.index.get_level_values("date"))
    rebal = rebalance_dates(on_dates, s.universe.rebalance_freq).union([on_dates.max()])
    panel = panel[on_dates.isin(rebal)]

    panel = panel.sort_index(level=["date", "symbol"])
    X = panel[feat_cols].astype(float)
    y = panel["label"].astype(float)
    dates = pd.DatetimeIndex(panel.index.get_level_values("date"))
    log.info(
        "Dataset: %d rows, %d features, %d unique dates",
        len(panel),
        len(feat_cols),
        dates.nunique(),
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
    *,
    purge_days: int,
) -> tuple[TrainingDataset, TrainingDataset]:
    """Sub-select train and test windows by date.

    A train row dated ``t`` is kept only if its label ends before the test starts
    (``t + purge_days < test_start``): a 12-month label from late in the train window
    would otherwise carry test-period returns into tuning.
    """
    train_mask = (
        (ds.dates >= pd.Timestamp(train_start))
        & (ds.dates <= pd.Timestamp(train_end))
        & (ds.dates + pd.Timedelta(days=purge_days) < pd.Timestamp(test_start))
    )
    test_mask = (ds.dates >= pd.Timestamp(test_start)) & (ds.dates <= pd.Timestamp(test_end))

    def slice_with_mask(mask):
        return TrainingDataset(
            X=ds.X.loc[mask],
            y=ds.y.loc[mask],
            dates=pd.DatetimeIndex(ds.dates[mask]),
            feature_cols=ds.feature_cols,
        )

    return slice_with_mask(train_mask), slice_with_mask(test_mask)
