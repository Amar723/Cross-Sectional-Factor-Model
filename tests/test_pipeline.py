"""Factor neutralisation pipeline tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.factors.pipeline import (
    fillna_neutral,
    mcap_neutralize,
    sector_neutralize,
    winsorize_per_date,
    zscore_per_date,
)


def _panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", "2024-01-05")
    rows = []
    sectors = {"AAA": "Tech", "BBB": "Tech", "CCC": "Health", "DDD": "Health", "EEE": "Energy"}
    for d in dates:
        for i, (sym, sector) in enumerate(sectors.items()):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "sector": sector,
                    "log_mcap": np.log(1e9 * (i + 1)),
                    "x": float(i),
                    "y": float(i * i),
                }
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"])


def test_winsorize_clips_extremes():
    df = _panel().copy()
    # Make one extreme value
    df.loc[(df.index.get_level_values("date")[0], "EEE"), "x"] = 100.0
    out = winsorize_per_date(df, ["x"], pct=(0.0, 0.99))
    # 100 should now be clipped to the 99th pct of the cross section
    assert out.loc[(df.index.get_level_values("date")[0], "EEE"), "x"] < 100.0


def test_zscore_per_date_has_zero_mean_and_unit_std():
    df = _panel().copy()
    out = zscore_per_date(df, ["x", "y"])
    grp = out.groupby(level="date")[["x", "y"]]
    means = grp.mean().abs()
    stds = grp.std()
    assert (means < 1e-9).all().all()
    assert ((stds - 1.0).abs() < 1e-9).all().all()


def test_sector_neutralize_demeans_within_sector():
    df = _panel().copy()
    out = sector_neutralize(df, ["x"])
    grp = out.groupby([out.index.get_level_values("date"), out["sector"]])["x"]
    means = grp.mean().abs()
    assert (means < 1e-9).all()


def test_mcap_neutralize_orthogonalises():
    df = _panel().copy()
    out = mcap_neutralize(df, ["x"])
    # After residualisation, residual should be uncorrelated with log_mcap per date.
    for _, sub in out.groupby(level="date"):
        if sub.shape[0] < 2:
            continue
        c = np.corrcoef(sub["x"], sub["log_mcap"])[0, 1]
        assert abs(c) < 1e-6


def test_fillna_neutral():
    df = _panel().copy()
    df.loc[df.index[0], "x"] = np.nan
    out = fillna_neutral(df, ["x"], value=0.0)
    assert out["x"].isna().sum() == 0
