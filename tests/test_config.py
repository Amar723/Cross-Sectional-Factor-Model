"""Smoke tests for the config loader."""

from __future__ import annotations

import os

from csfm.config import load_settings


def test_default_config_is_asx() -> None:
    s = load_settings()
    assert s.universe.currency == "AUD"
    assert s.universe.benchmark_symbol == "XSO"
    assert s.factors.statement_frequency == "annual"
    assert s.factors.use_report_dates is True


def test_pit_floors_are_derived_from_position_size() -> None:
    pit = load_settings().universe.pit
    assert pit.min_mcap == pit.position_size / pit.max_position_pct_of_mcap
    assert pit.min_adv == pit.position_size / (pit.max_participation * pit.max_days_to_build)
    pit.min_mcap_override = 5.0
    assert pit.min_mcap == 5.0


def test_settings_loads_from_yaml() -> None:
    s = load_settings()
    assert s.splits.train_start < s.splits.train_end
    assert s.splits.test_start < s.splits.test_end
    assert 0 < s.factors.winsorize_pct[0] < s.factors.winsorize_pct[1] < 1


def test_data_paths_resolved_to_absolute() -> None:
    s = load_settings()
    assert os.path.isabs(s.data.root_dir)
    assert os.path.isabs(s.data.duckdb_path)


def test_env_override(monkeypatch) -> None:
    monkeypatch.setenv("CSFM_EODHD__RETRY_ATTEMPTS", "7")
    s = load_settings()
    assert s.eodhd.retry_attempts == 7


def test_api_keys_come_from_the_environment_or_a_dotenv_file(tmp_path, monkeypatch):
    from csfm import config

    monkeypatch.setattr(config, "_project_root", lambda: tmp_path)
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    cfg = config.EodhdCfg()
    assert cfg.api_key is None  # nothing set anywhere

    (tmp_path / ".env").write_text('# keys\nexport EODHD_API_KEY = "abc.123"\nOTHER=x\n')
    assert cfg.api_key == "abc.123"

    monkeypatch.setenv("EODHD_API_KEY", "from-env")  # the process environment wins
    assert cfg.api_key == "from-env"
