"""build_dataset keeps only point-in-time members that are liquid that day."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from csfm.data.store import ensure_dirs, write_parquet_partitioned
from csfm.factors.pipeline import persist_features
from csfm.ml.dataset import build_dataset


def test_universe_membership_and_liquidity_filter(tmp_settings, fake_prices):
    ensure_dirs(tmp_settings)
    px = fake_prices.copy()
    thin = (px["symbol"] == "AAA") & (px["date"] >= "2024-11-01")
    px.loc[thin, "volume"] = 10.0  # AAA turns illiquid in November
    write_parquet_partitioned(
        px.assign(year=px["date"].dt.year), tmp_settings.data.prices_dir, ["symbol", "year"]
    )
    pd.DataFrame(
        {
            "symbol": ["AAA", "BBB"],
            "start_date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "end_date": pd.to_datetime(
                ["2024-12-31", "2024-06-28"]
            ),  # BBB leaves the index in June
            "sector": ["Tech", "Tech"],
        }
    ).to_parquet(Path(tmp_settings.data.root_dir) / "universe.parquet", index=False)
    feats = px.set_index(["date", "symbol"])[["close"]].rename(columns={"close": "f1"})
    persist_features(tmp_settings, feats)

    idx = build_dataset(tmp_settings).X.index
    bbb = idx[idx.get_level_values("symbol") == "BBB"].get_level_values("date")
    aaa = idx[idx.get_level_values("symbol") == "AAA"].get_level_values("date")
    assert len(bbb) and bbb.max() <= pd.Timestamp("2024-06-28")
    assert len(aaa) and aaa.max() < pd.Timestamp("2024-12-02")  # 20d ADV < $1M after ~20 thin days
