"""Purged K-fold cross-validation with embargo (Lopez de Prado, AFML).

The training labels are 5-day forward returns, so a vanilla KFold on dates
will leak: a sample with timestamp T uses the close at T+5 -- if T+5 falls
inside another fold, information bleeds across folds.

:class:`PurgedKFold`:

* Splits the sorted unique-date axis into K contiguous test folds.
* For each test fold ``[t0, t1]`` it *purges* train samples with timestamps
  in ``[t0 - horizon, t1 + horizon]`` (where ``horizon`` is the label
  forward-return horizon).
* Adds an *embargo* of ``embargo_pct * n_dates`` extra dates immediately
  after each test fold to defeat any residual serial-correlation leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Settings


@dataclass
class FoldIndex:
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


class PurgedKFold:
    """Date-aware K-fold splitter with purge + embargo.

    Parameters
    ----------
    n_splits
        Number of contiguous-date folds.
    purge_horizon_days
        Forward-return horizon. Samples whose label window overlaps the
        test fold are removed from training.
    embargo_pct
        Fraction of the unique-date axis embargoed after each test fold.
    """

    def __init__(
        self, n_splits: int = 5, purge_horizon_days: int = 5, embargo_pct: float = 0.01
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.purge_horizon_days = purge_horizon_days
        self.embargo_pct = embargo_pct

    @classmethod
    def from_settings(cls, s: Settings) -> PurgedKFold:
        return cls(
            n_splits=s.cv.n_splits,
            purge_horizon_days=s.cv.purge_horizon_days,
            embargo_pct=s.cv.embargo_pct,
        )

    def split(self, dates: pd.Series | pd.DatetimeIndex) -> list[FoldIndex]:
        """Yield FoldIndex objects given a per-row date axis."""
        dates_arr = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
        unique_sorted = pd.DatetimeIndex(np.sort(dates_arr.unique()))
        n_unique = len(unique_sorted)
        if n_unique < self.n_splits:
            raise ValueError(f"Only {n_unique} unique dates; need >= {self.n_splits}")

        embargo = max(1, int(np.ceil(self.embargo_pct * n_unique)))
        purge = pd.Timedelta(days=self.purge_horizon_days)
        fold_bounds = np.array_split(np.arange(n_unique), self.n_splits)

        out: list[FoldIndex] = []
        for k, idx_range in enumerate(fold_bounds):
            test_start = unique_sorted[idx_range[0]]
            test_end = unique_sorted[idx_range[-1]]
            embargo_end = unique_sorted[min(n_unique - 1, idx_range[-1] + embargo)]

            test_mask = (dates_arr >= test_start) & (dates_arr <= test_end)
            test_idx = np.where(test_mask)[0]

            train_lo = test_start - purge
            train_hi = embargo_end + purge
            train_mask = (dates_arr < train_lo) | (dates_arr > train_hi)
            train_idx = np.where(train_mask)[0]

            out.append(
                FoldIndex(
                    fold=k,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    train_dates=pd.DatetimeIndex(np.sort(dates_arr.iloc[train_idx].unique())),
                    test_dates=pd.DatetimeIndex(np.sort(dates_arr.iloc[test_idx].unique())),
                )
            )
        return out
