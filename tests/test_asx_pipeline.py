"""QSM-2 + QSM-3 together: synthetic stores -> eligibility -> features, on the ASX path.

The market is made up (see ``_asx_data.core_specs``): five large "index" names, six
investable mid caps, and one name per way of failing the screen. What is being tested
is the plumbing and its timing rules, not any claim about the real ASX.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csfm.data.asx.fundamentals import (
    normalise_fundamentals,
    replace_symbol_partitions,
    write_fundamentals,
)
from csfm.data.asx.schema import ALL_ITEMS
from csfm.data.asx.universe import (
    build_asx_eligibility,
    eligible_mask,
    load_eligibility,
    pit_market_cap,
)
from csfm.data.store import ensure_dirs, load_prices, read_parquet_dataset
from csfm.factors.pipeline import build_features, load_features

from ._asx_data import core_specs, make_master, make_prices, small_pit

REVENUE = {"H1_21": 0.8, "H2_21": 1.2, "H1_22": 1.1}  # multiples of a name's base revenue
NEVER_ELIGIBLE = {"SMALL", "PENNY", "ILLIQ", "SPARSE", "ETF1", "XSO"}


def base_revenue(symbol: str) -> float:
    return 100.0 + (sum(map(ord, symbol)) % 37) * 7.0  # deterministic, varies by name


def wide_statements(symbols: list[tuple[str, float]]) -> pd.DataFrame:
    rows = []
    halves = [
        ("2021-06-30", "2021-08-27", REVENUE["H1_21"]),
        ("2021-12-31", "2022-02-25", REVENUE["H2_21"]),
        ("2022-06-30", "2022-08-26", REVENUE["H1_22"]),
    ]
    for symbol, shares in symbols:
        for period_end, reported, mult in halves:
            rows.append(
                {
                    **dict.fromkeys(ALL_ITEMS, np.nan),
                    "symbol": symbol,
                    "period_end": pd.Timestamp(period_end),
                    "report_date": pd.Timestamp(reported),
                    "period_months": 6,
                    "currency": "AUD",
                    "totalRevenue": base_revenue(symbol) * mult,
                    "netIncome": base_revenue(symbol) * mult * 0.1,
                    "totalShareholderEquity": base_revenue(symbol) * 3,
                    "shares_outstanding": shares,
                }
            )
    return pd.DataFrame(rows)


def wiggle(prices: pd.DataFrame) -> pd.DataFrame:
    """Give every series a reproducible random walk so returns and betas are not degenerate."""
    rng = np.random.default_rng(11)
    out = prices.copy()
    factor = out.groupby("symbol")["close"].transform(
        lambda s: np.exp(np.cumsum(rng.normal(0, 0.01, len(s))))
    )
    for col in ("open", "high", "low", "close", "adj_close"):
        out[col] = out[col] * factor
    return out


@pytest.fixture
def market(asx_settings):
    s = small_pit(asx_settings)
    s.factors.winsorize_pct = (0.0, 1.0)  # leave the factor values raw so they can be checked
    s.factors.sector_neutralize = False
    s.factors.mcap_neutralize = False
    s.factors.zscore_per_date = False
    s.factors.fillna_neutral = False
    ensure_dirs(s)

    specs = core_specs()
    px = wiggle(make_prices(specs, index_symbol="XSO"))
    px["year"] = px["date"].dt.year
    replace_symbol_partitions(px, Path(s.data.prices_dir), ["symbol", "year"])

    master = make_master(specs)
    master.to_parquet(s.data.security_master_path, index=False)

    wide = wide_statements([(sp.symbol, sp.shares) for sp in specs if sp.security_type != "ETF"])
    datasets, _ = normalise_fundamentals(wide, s)
    write_fundamentals(s, datasets)
    return s


def eligibility(s) -> pd.DataFrame:
    return build_asx_eligibility(s)


# ---------------------------------------------------------------------------


def test_features_hold_only_names_eligible_at_the_time(market):
    elig = eligibility(market)
    build_features(market, ["price", "fundamental"])
    feats = load_features(market)
    names = set(feats.index.get_level_values("symbol"))
    assert names and not names & NEVER_ELIGIBLE
    assert eligible_mask(feats.index, load_eligibility(market)).all()
    assert {f"MID{i}" for i in range(1, 7)} <= names
    # the table the features were filtered with is the one on disk
    assert elig["eligible"].any() and len(load_eligibility(market)) == len(elig)


def test_a_name_that_stops_trading_leaves_the_features(market):
    eligibility(market)
    build_features(market, ["price"])
    feats = load_features(market).reset_index()
    gone = feats[feats["symbol"] == "GONE"]
    assert gone.empty or gone["date"].max() <= pd.Timestamp("2022-06-15")
    assert not feats[feats["symbol"] == "SUSP"]["date"].gt("2022-07-15").any()


def test_value_ratios_use_the_market_cap_known_on_each_day(market):
    """sales_yield x PIT market cap must give back the trailing revenue that was public."""
    eligibility(market)
    build_features(market, ["price", "fundamental"])
    feats = load_features(market)
    prices = load_prices(market)
    prices["symbol"] = prices["symbol"].astype(str)
    mcap = pit_market_cap(
        prices, read_parquet_dataset(Path(market.data.fundamentals_dir) / "shares"), market
    )
    mcap = mcap.set_index(["date", "symbol"])["mcap"]

    def ttm(day: str, symbol: str = "MID1") -> float:
        return (
            feats.loc[(pd.Timestamp(day), symbol), "sales_yield"]
            * mcap.loc[(pd.Timestamp(day), symbol)]
        )

    r0 = base_revenue("MID1")
    assert np.isnan(
        feats.loc[(pd.Timestamp("2022-02-25"), "MID1"), "sales_yield"]
    )  # report not yet out
    assert ttm("2022-02-28") == pytest.approx(r0 * (REVENUE["H1_21"] + REVENUE["H2_21"]))
    assert ttm("2022-08-26") == pytest.approx(
        r0 * (REVENUE["H1_21"] + REVENUE["H2_21"])
    )  # H1 22 not out
    assert ttm("2022-08-29") == pytest.approx(r0 * (REVENUE["H2_21"] + REVENUE["H1_22"]))
    # the market cap moves daily, so the ratio does too
    a, b = pd.Timestamp("2022-09-01"), pd.Timestamp("2022-10-03")
    assert feats.loc[(a, "MID1"), "sales_yield"] != feats.loc[(b, "MID1"), "sales_yield"]


def test_building_features_without_an_eligibility_table_is_an_error(market):
    with pytest.raises(RuntimeError, match="universe build"):
        build_features(market, ["price", "fundamental"])


def test_the_filter_can_be_switched_off(market):
    market.universe.pit.apply_to_features = False
    build_features(market, ["price"])
    names = set(load_features(market).index.get_level_values("symbol"))
    assert {"SMALL", "PENNY"} <= names  # the whole exchange, not just the investable set


def test_eligible_counts_are_logged_per_rebalance_date(market):
    elig = eligibility(market)
    counts = pd.read_csv(market.data.universe_counts_path)
    assert counts["date"].nunique() == elig["date"].nunique()
    assert counts["eligible"].max() >= market.universe.pit.min_eligible_names
