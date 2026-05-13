"""Pydantic-typed configuration loader.

Reads ``conf/config.yaml`` (or a path passed in) and exposes an immutable
``Settings`` object. Environment variables prefixed ``CSFM_`` override values
using ``__`` as the section separator (e.g. ``CSFM_ALPHA_VANTAGE__REQUESTS_PER_DAY=75``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class UniverseCfg(BaseModel):
    name: str = "russell3000"
    start_date: str = "2009-01-01"
    end_date: str = "2025-12-31"
    benchmark_symbol: str = "SPY"
    rebalance_freq: str = "W-MON"
    subset_top_n_by_adv: int = 300
    subset_lookback_days: int = 60
    subset_refresh_freq: str = "Q"
    min_price_usd: float = 5.0
    min_adv_usd: float = 1_000_000.0


class SplitsCfg(BaseModel):
    train_start: str = "2010-01-01"
    train_end: str = "2020-12-31"
    test_start: str = "2021-01-01"
    test_end: str = "2025-12-31"


class DataCfg(BaseModel):
    root_dir: str = "data"
    cache_dir: str = "data/cache"
    prices_dir: str = "data/prices"
    fundamentals_dir: str = "data/fundamentals"
    news_dir: str = "data/news"
    insider_dir: str = "data/insider"
    features_dir: str = "data/features"
    duckdb_path: str = "data/csfm.duckdb"

    def resolve(self, root: Path) -> DataCfg:
        """Make all paths absolute relative to project root."""
        return DataCfg(**{k: str((root / v).resolve()) for k, v in self.model_dump().items()})


class AlphaVantageCfg(BaseModel):
    api_key_env: str = "ALPHAVANTAGE_API_KEY"
    base_url: str = "https://www.alphavantage.co/query"
    requests_per_minute: int = 5
    requests_per_day: int = 25
    retry_attempts: int = 5
    retry_backoff_seconds: float = 2.0
    cache_ttl_days: int = 30

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)


class YFinanceCfg(BaseModel):
    batch_size: int = 100
    threads: int = 8
    retries: int = 3


class FactorsCfg(BaseModel):
    winsorize_pct: tuple[float, float] = (0.01, 0.99)
    zscore_per_date: bool = True
    sector_neutralize: bool = True
    mcap_neutralize: bool = True
    fillna_neutral: bool = True
    fundamental_publication_lag_days: int = 90

    @field_validator("winsorize_pct", mode="before")
    @classmethod
    def _coerce_tuple(cls, v: Any) -> tuple[float, float]:
        if isinstance(v, list | tuple):
            return (float(v[0]), float(v[1]))
        raise ValueError("winsorize_pct must be a 2-element list or tuple")


class CVCfg(BaseModel):
    n_splits: int = 5
    embargo_pct: float = 0.01
    purge_horizon_days: int = 5


class LabelCfg(BaseModel):
    forward_horizon_days: int = 5
    cross_sectional_demean: bool = True
    winsorize_pct: tuple[float, float] = (0.01, 0.99)

    @field_validator("winsorize_pct", mode="before")
    @classmethod
    def _coerce_tuple(cls, v: Any) -> tuple[float, float]:
        if isinstance(v, list | tuple):
            return (float(v[0]), float(v[1]))
        raise ValueError("winsorize_pct must be a 2-element list or tuple")


class LGBMCfg(BaseModel):
    objective: str = "lambdarank"
    n_estimators: int = 1000
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 100
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 5
    lambda_l2: float = 1.0
    early_stopping_rounds: int = 50
    eval_at: list[int] = Field(default_factory=lambda: [50])
    n_jobs: int = -1
    seed: int = 42


class OptunaCfg(BaseModel):
    n_trials: int = 30
    timeout_seconds: int = 1800


class TFTCfg(BaseModel):
    enabled: bool = False
    lookback_days: int = 60
    hidden_size: int = 64
    num_heads: int = 4
    dropout: float = 0.1
    learning_rate: float = 0.001
    max_epochs: int = 30
    batch_size: int = 1024
    num_workers: int = 4


class EnsembleCfg(BaseModel):
    weights: dict[str, float] = Field(default_factory=lambda: {"lgbm": 0.6, "tft": 0.4})


class ModelsCfg(BaseModel):
    lgbm: LGBMCfg = Field(default_factory=LGBMCfg)
    optuna: OptunaCfg = Field(default_factory=OptunaCfg)
    tft: TFTCfg = Field(default_factory=TFTCfg)
    ensemble: EnsembleCfg = Field(default_factory=EnsembleCfg)


class PortfolioCfg(BaseModel):
    long_quantile: float = 0.9
    short_quantile: float = 0.1
    gross_leverage: float = 2.0
    per_name_max_weight: float = 0.015
    sector_neutral: bool = True
    beta_neutral: bool = True
    turnover_penalty: float = 0.001


class CostsCfg(BaseModel):
    fixed_bps: float = 5.0
    half_spread_floor_bps: float = 2.0
    impact_coefficient: float = 0.10
    short_borrow_bps: float = 50.0


class ReportingCfg(BaseModel):
    output_dir: str = "reports"
    benchmark: str = "SPY"
    risk_free_rate: float = 0.02


class LoggingCfg(BaseModel):
    level: str = "INFO"
    format: str = "[%(asctime)s] %(levelname)s %(name)s :: %(message)s"


_YAML_PATH_VAR: dict[str, Path | None] = {"path": None}


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Loads a YAML file as a low-priority settings source.

    Lower priority than env vars and init kwargs so a ``CSFM_*`` env var
    will always override the corresponding YAML key.
    """

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        path = _YAML_PATH_VAR["path"] or _project_root() / "conf" / "config.yaml"
        self._data: dict[str, Any] = {}
        if path.exists():
            with path.open() as f:
                self._data = yaml.safe_load(f) or {}

    def get_field_value(self, field, field_name: str) -> tuple[Any, str, bool]:  # type: ignore[override]
        if field_name in self._data:
            return self._data[field_name], field_name, False
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return self._data


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CSFM_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    universe: UniverseCfg = Field(default_factory=UniverseCfg)
    splits: SplitsCfg = Field(default_factory=SplitsCfg)
    data: DataCfg = Field(default_factory=DataCfg)
    alpha_vantage: AlphaVantageCfg = Field(default_factory=AlphaVantageCfg)
    yfinance: YFinanceCfg = Field(default_factory=YFinanceCfg)
    factors: FactorsCfg = Field(default_factory=FactorsCfg)
    cv: CVCfg = Field(default_factory=CVCfg)
    label: LabelCfg = Field(default_factory=LabelCfg)
    models: ModelsCfg = Field(default_factory=ModelsCfg)
    portfolio: PortfolioCfg = Field(default_factory=PortfolioCfg)
    costs: CostsCfg = Field(default_factory=CostsCfg)
    reporting: ReportingCfg = Field(default_factory=ReportingCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)

    project_root: Path = Field(default_factory=_project_root)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Order = priority (highest first): init kwargs > env > dotenv > YAML > secrets
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load Settings, applying env-var overrides on top of YAML."""
    root = _project_root()
    _YAML_PATH_VAR["path"] = Path(config_path) if config_path else None
    settings = Settings()
    settings.data = settings.data.resolve(root)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached process-global settings."""
    return load_settings()
