"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from csfm.config import Settings, load_settings


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Settings rooted at a tmp directory so tests never touch real data/."""
    s = load_settings()
    s.data.root_dir = str(tmp_path / "data")
    s.data.cache_dir = str(tmp_path / "data" / "cache")
    s.data.prices_dir = str(tmp_path / "data" / "prices")
    s.data.fundamentals_dir = str(tmp_path / "data" / "fundamentals")
    s.data.news_dir = str(tmp_path / "data" / "news")
    s.data.insider_dir = str(tmp_path / "data" / "insider")
    s.data.features_dir = str(tmp_path / "data" / "features")
    s.data.duckdb_path = str(tmp_path / "data" / "csfm.duckdb")
    return s


@pytest.fixture
def fake_prices() -> pd.DataFrame:
    """Tiny synthetic OHLCV panel for 3 symbols x ~1y of business days."""
    dates = pd.bdate_range("2024-01-02", "2024-12-31")
    rows: list[dict] = []
    for sym, base in (("AAA", 100.0), ("BBB", 50.0), ("SPY", 500.0)):
        for i, d in enumerate(dates):
            px = base * (1.0 + 0.0005 * i + 0.01 * ((-1) ** i))
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": px * 0.999,
                    "high": px * 1.005,
                    "low": px * 0.995,
                    "close": px,
                    "adj_close": px,
                    "volume": 1_000_000.0 + 1000.0 * i,
                }
            )
    return pd.DataFrame(rows)
