"""Pydantic-typed configuration loader.

Reads ``conf/config.yaml`` (or a path passed in) and exposes an immutable
``Settings`` object. Environment variables prefixed ``CSFM_`` override values
using ``__`` as the section separator (e.g. ``CSFM_EODHD__RETRY_ATTEMPTS=6``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _env_or_dotenv(name: str) -> str | None:
    """A key from the process environment, else from ``.env`` in the project root.

    Keys stay out of YAML and out of chat: put ``NAME=value`` in ``.env`` (git-ignored).
    The process environment wins, so ``export NAME=...`` still overrides the file.
    """
    value = os.environ.get(name)
    if value:
        return value
    path = _project_root() / ".env"
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        if key.strip().removeprefix("export ").strip() == name:
            return val.strip().strip("\"'") or None
    return None


class PitUniverseCfg(BaseModel):
    """Point-in-time investable-universe rules .

    Every number is in AUD. The liquidity and size floors are *derived* from
    ``position_size`` so the reasoning stays attached to the numbers; see
    ``docs/asx_universe.md``. ``position_size`` is an ASSUMPTION, not a Datt
    Capital figure -- change it to whatever the intended per-name position is.
    """

    # "Outside the S&P/ASX 100", approximated by market-cap rank because
    # historical index membership is not free. A name already excluded stays
    # excluded until it falls ``index_rank_buffer`` places past the cut-off
    # (hysteresis, so names near rank 100 don't flip in and out weekly).
    exclude_top_n_by_mcap: int = 100
    index_rank_buffer: int = 10
    # Large-cap mode (an S&P/ASX 200 stand-in): when set, the universe is the top N by
    # median value traded instead, and exclude_top_n_by_mcap is ignored. Value traded,
    # not market cap, because pre-2018 share counts are survivors only while prices
    # include delisted names. The buffer above applies to the new cut-off too.
    include_top_n_by_adv: int | None = None

    position_size: float = 2_000_000.0  # AUD per name (ASSUMED)
    max_position_pct_of_mcap: float = 0.02  # own at most 2% of a company
    max_participation: float = 0.15  # share of median daily value we may be
    max_days_to_build: int = 10  # trading days allowed to build the position
    # None -> derive from the three rules above; a number overrides them.
    min_mcap_override: float | None = None
    min_adv_override: float | None = None

    min_price: float = 0.50  # ASX tick is 0.5c above 10c: >=1% of price at 50c
    min_listing_days: int = 120  # trading days of history before a name is eligible
    adv_lookback_days: int = 60
    min_traded_days_frac: float = 0.8  # share of lookback days with volume > 0
    max_days_since_trade: int = 5  # stale / suspended names are not tradeable
    min_eligible_names: int = 60  # warn when a rebalance date has fewer

    # Pre-revenue resources and biotech names are flagged on every row. With
    # the switch on they are also excluded; with it off they stay in the
    # universe and the flags let you model them separately.
    exclude_pre_revenue_resources_biotech: bool = True
    pre_revenue_threshold: float = 1_000_000.0  # TTM revenue (AUD) below this
    # A name is "resources" / "biotech" when its sector is listed here or its
    # industry text contains a keyword. Both are deliberately broad: the
    # pre-revenue test below is what narrows them to explorers and developers.
    resource_sectors: list[str] = Field(
        default_factory=lambda: ["materials", "energy", "basic materials"]
    )
    resource_keywords: list[str] = Field(
        default_factory=lambda: [
            "metals",
            "mining",
            "gold",
            "silver",
            "copper",
            "steel",
            "aluminum",
            "aluminium",
            "uranium",
            "coal",
            "oil",
            "gas",
            "precious",
            "lithium",
        ]
    )
    biotech_sectors: list[str] = Field(default_factory=lambda: ["health care", "healthcare"])
    biotech_keywords: list[str] = Field(
        default_factory=lambda: ["biotech", "pharmaceutical", "life sciences", "medical device"]
    )
    # Security types dropped before ranking (matched case-insensitively).
    exclude_security_types: list[str] = Field(
        default_factory=lambda: [
            "etf",
            "fund",
            "preferred",
            "warrant",
            "right",
            "unit trust",
            "bond",
            "note",
        ]
    )
    apply_to_features: bool = True  # restrict the factor cross-section to eligible names

    @property
    def min_mcap(self) -> float:
        if self.min_mcap_override is not None:
            return self.min_mcap_override
        return self.position_size / self.max_position_pct_of_mcap

    @property
    def min_adv(self) -> float:
        if self.min_adv_override is not None:
            return self.min_adv_override
        return self.position_size / (self.max_participation * self.max_days_to_build)


class UniverseCfg(BaseModel):
    name: str = "asx_ex_asx100"
    currency: str = "AUD"
    start_date: str = "2009-01-01"
    end_date: str = "2026-11-30"
    benchmark_symbol: str = "XSO"
    rebalance_freq: str = "W-MON"
    pit: PitUniverseCfg = Field(default_factory=PitUniverseCfg)
    # QSM-2 spot check: at least ``delisting_spot_check_min`` of these codes must
    # exist in the price store and stop trading before the end of the data.
    # Codes are from memory, so confirm them against your vendor.
    delisting_spot_check: list[str] = Field(
        default_factory=lambda: ["DSH", "ARI", "VAH", "HSO", "SRX", "AIO", "FXJ"]
    )
    delisting_spot_check_min: int = 5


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
    features_dir: str = "data/features"
    duckdb_path: str = "data/csfm.duckdb"
    security_master_path: str = "data/security_master.parquet"
    audit_path: str = "data/audit_asx.json"
    universe_counts_path: str = "data/universe_pit_counts.csv"

    def resolve(self, root: Path) -> DataCfg:
        """Make all paths absolute relative to project root."""
        return DataCfg(**{k: str((root / v).resolve()) for k, v in self.model_dump().items()})


class EodhdCfg(BaseModel):
    """EODHD (eodhd.com) adapter settings for ASX data.

    ``AU`` is the ASX code (tickers like ``BHP.AU``), confirmed by a live call
    on 2026-12-03. ``AXSO.INDX`` is the S&P/ASX Small Ordinaries on EODHD.
    """

    api_key_env: str = "EODHD_API_KEY"
    base_url: str = "https://eodhd.com/api"
    exchange_code: str = "AU"
    benchmark_code: str = "AXSO.INDX"
    min_interval_seconds: float = 0.05
    retry_attempts: int = 4
    retry_backoff_seconds: float = 2.0
    cache_ttl_days: int = 30
    timeout_seconds: float = 60.0

    @property
    def api_key(self) -> str | None:
        return _env_or_dotenv(self.api_key_env)


class FactorsCfg(BaseModel):
    winsorize_pct: tuple[float, float] = (0.01, 0.99)
    zscore_per_date: bool = True
    sector_neutralize: bool = True
    mcap_neutralize: bool = True
    fillna_neutral: bool = True
    fundamental_publication_lag_days: int = 90
    # Cadence of the statements fed to the fundamental factors. ASX companies
    # report half-yearly, so the ASX config uses "semiannual" (2 periods/year).
    statement_frequency: str = "quarterly"
    # True: a value becomes visible on its ``reportedDate`` (+ buffer) when the
    # data carries one. The fixed lag above is then only the fallback for
    # rows with no report date. False: always use the fixed lag.
    use_report_dates: bool = False
    report_date_buffer_days: int = 1
    # Statements not in this currency are dropped (no FX conversion yet).
    statement_currency: str = "AUD"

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
    # Return added when a stock stops trading for good inside the horizon; None leaves it NaN.
    delisting_return: float | None = None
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


class CompositeCfg(BaseModel):
    """Frozen multi-signal score (``csfm.ml.composite``): chosen on data before the test."""

    select_start: str = "2010-01-01"
    select_end: str = "2019-12-31"  # every 12-month label known by December 2020
    fdr: float = 0.10
    max_families: int = 5
    nw_lags: int = 12


class ModelsCfg(BaseModel):
    composite: CompositeCfg = Field(default_factory=CompositeCfg)
    lgbm: LGBMCfg = Field(default_factory=LGBMCfg)
    optuna: OptunaCfg = Field(default_factory=OptunaCfg)
    tft: TFTCfg = Field(default_factory=TFTCfg)
    ensemble: EnsembleCfg = Field(default_factory=EnsembleCfg)


class PortfolioCfg(BaseModel):
    top_n: int = 20  # long-only book size for the top_n construction
    long_quantile: float = 0.9
    short_quantile: float = 0.1
    gross_leverage: float = 2.0
    per_name_max_weight: float = 0.015
    sector_neutral: bool = True
    beta_neutral: bool = True
    turnover_penalty: float = 0.001


class FundCfg(BaseModel):
    """The pre-registered fund rules (docs/fund_rules.md). Change them only via its change log."""

    nav: float = 50_000_000.0  # A$, held constant for liquidity and costs (assumption)
    buy_rank: int = 20
    sell_rank: int = 50
    min_names: int = 15
    max_names: int = 25
    score_smoothing: int = 3  # months of scores averaged before ranking
    cash_target: float = 0.10
    cash_min: float = 0.05
    cash_max: float = 0.15
    max_weight_at_buy: float = 0.08
    max_weight_drift: float = 0.10
    sector_cap: float = 0.50
    liquidity_days: int = 10
    liquidity_participation: float = 0.20
    drift_band: float = 0.015
    weighting: str = "auto"  # equal | tiered | auto (best-ideas rule decides)
    tier_sizes: list[int] = Field(default_factory=lambda: [5, 10])
    tier_weights: list[float] = Field(default_factory=lambda: [0.08, 0.035])
    best_ideas_min_t: float = 1.5
    stop_from_cost: float = -0.25
    stop_vs_bench_3m: float = -0.20
    stop_keep_rank: int = 30
    explorer_max_weight: float = 0.03
    explorer_max_total: float = 0.40
    brokerage_bps: float = 10.0
    min_half_spread_bps: float = 20.0
    impact_vol_mult: float = 0.5
    cost_multiplier: float = 1.0
    cost_aware_selection: bool = True
    replacement_cost_hurdle: float = Field(default=1.25, ge=1.0)
    alpha_calibration_min_months: int = Field(default=12, ge=1)
    mgmt_fee: float = 0.0154
    perf_fee: float = 0.205
    cash_rate_path: str = "reference/rba_cash_rate.csv"
    bench_rank_lo: int = 101
    bench_rank_hi: int = 300


class CostsCfg(BaseModel):
    fixed_bps: float = 5.0
    half_spread_floor_bps: float = 2.0
    impact_coefficient: float = 0.10
    short_borrow_bps: float = 50.0


class DelistingCfg(BaseModel):
    """Source-linked ASX terminal outcomes and unknown-outcome sensitivity."""

    enabled: bool = True
    outcomes_path: str = "conf/asx_delisting_outcomes.csv"
    stale_calendar_days: int = Field(default=30, ge=1)
    unknown_return: float = Field(default=-0.30, ge=-1.0)
    sensitivity_returns: list[float] = Field(default_factory=lambda: [-1.0, -0.30, 0.0])

    @field_validator("sensitivity_returns")
    @classmethod
    def _validate_sensitivity_returns(cls, values: list[float]) -> list[float]:
        if not values or any(value < -1.0 for value in values):
            raise ValueError("sensitivity_returns must be non-empty and no return may be below -1")
        return values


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

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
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
    eodhd: EodhdCfg = Field(default_factory=EodhdCfg)
    factors: FactorsCfg = Field(default_factory=FactorsCfg)
    cv: CVCfg = Field(default_factory=CVCfg)
    label: LabelCfg = Field(default_factory=LabelCfg)
    models: ModelsCfg = Field(default_factory=ModelsCfg)
    portfolio: PortfolioCfg = Field(default_factory=PortfolioCfg)
    costs: CostsCfg = Field(default_factory=CostsCfg)
    fund: FundCfg = Field(default_factory=FundCfg)
    delistings: DelistingCfg = Field(default_factory=DelistingCfg)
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
