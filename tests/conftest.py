"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from csfm.config import Settings, load_settings

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"


def _rooted(s: Settings, tmp_path: Path) -> Settings:
    """Point every data path at a tmp directory so tests never touch real data/."""
    s.data.root_dir = str(tmp_path / "data")
    s.data.cache_dir = str(tmp_path / "data" / "cache")
    s.data.prices_dir = str(tmp_path / "data" / "prices")
    s.data.fundamentals_dir = str(tmp_path / "data" / "fundamentals")
    s.data.features_dir = str(tmp_path / "data" / "features")
    s.data.duckdb_path = str(tmp_path / "data" / "csfm.duckdb")
    s.data.security_master_path = str(tmp_path / "data" / "security_master.parquet")
    s.data.audit_path = str(tmp_path / "data" / "audit_asx.json")
    s.data.universe_counts_path = str(tmp_path / "data" / "universe_pit_counts.csv")
    return s


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Generic settings: quarterly statements, fixed publication lag, SPY-named benchmark.

    The generic factor / ML / backtest tests were written against these
    mechanics (and the ``fake_prices`` fixture names its benchmark SPY).
    """
    s = _rooted(load_settings(), tmp_path)
    s.universe.benchmark_symbol = "SPY"
    s.factors.statement_frequency = "quarterly"
    s.factors.use_report_dates = False
    s.universe.pit.apply_to_features = False
    s.label.delisting_return = None
    s.splits.train_start, s.splits.train_end = "2010-01-01", "2020-12-31"
    s.splits.test_start, s.splits.test_end = "2021-01-01", "2025-12-31"
    return s


@pytest.fixture
def asx_settings(tmp_path: Path) -> Settings:
    """The default ASX configuration (``conf/config.yaml``), rooted at a tmp dir.

    The synthetic statements are half-yearly, so the half-year path is under test
    here; the shipped config's annual setting is covered in test_asx_fundamentals.
    """
    s = _rooted(load_settings(), tmp_path)
    s.factors.statement_frequency = "semiannual"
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
