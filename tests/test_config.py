"""Smoke tests for the config loader."""

from __future__ import annotations

import os

from csfm.config import load_settings


def test_settings_loads_from_yaml() -> None:
    s = load_settings()
    assert s.universe.name == "russell3000"
    assert s.universe.benchmark_symbol == "SPY"
    assert s.splits.train_start < s.splits.train_end
    assert s.splits.test_start < s.splits.test_end
    assert 0 < s.factors.winsorize_pct[0] < s.factors.winsorize_pct[1] < 1


def test_data_paths_resolved_to_absolute() -> None:
    s = load_settings()
    assert os.path.isabs(s.data.root_dir)
    assert os.path.isabs(s.data.duckdb_path)


def test_env_override(monkeypatch) -> None:
    monkeypatch.setenv("CSFM_ALPHA_VANTAGE__REQUESTS_PER_DAY", "75")
    s = load_settings()
    assert s.alpha_vantage.requests_per_day == 75
