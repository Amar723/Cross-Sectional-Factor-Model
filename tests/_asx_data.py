"""Synthetic ASX fixtures shared by the ASX tests. Nothing here is real market data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from csfm.config import Settings


@dataclass
class Spec:
    """One synthetic listing. Prices are flat so market caps are exactly price x shares."""

    symbol: str
    price: float = 2.0
    shares: float = 2e8
    volume: float = 500_000.0
    first: str = "2022-01-03"
    last: str = "2022-12-30"
    zero_vol_every: int = 0  # every k-th day has zero volume (0 = never)
    sector: str = "Industrials"
    industry: str = "Machinery"
    security_type: str = "Common Stock"
    shares_published: str = "2021-12-31"
    extra_shares: list[tuple[str, float]] = field(default_factory=list)  # (published, shares)


def make_prices(specs: list[Spec], index_symbol: str | None = None) -> pd.DataFrame:
    rows = []
    for sp in specs:
        days = pd.bdate_range(sp.first, sp.last)
        vol = np.full(len(days), sp.volume)
        if sp.zero_vol_every:
            vol[:: sp.zero_vol_every] = 0.0
        rows.append(
            pd.DataFrame(
                {
                    "date": days,
                    "symbol": sp.symbol,
                    "open": sp.price,
                    "high": sp.price,
                    "low": sp.price,
                    "close": sp.price,
                    "adj_close": sp.price,
                    "volume": vol,
                }
            )
        )
    if index_symbol:
        days = pd.bdate_range(min(s.first for s in specs), max(s.last for s in specs))
        rows.append(
            pd.DataFrame(
                {
                    "date": days,
                    "symbol": index_symbol,
                    "open": 1000.0,
                    "high": 1000.0,
                    "low": 1000.0,
                    "close": 1000.0,
                    "adj_close": 1000.0,
                    "volume": 0.0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def make_shares(specs: list[Spec]) -> pd.DataFrame:
    rows = []
    for sp in specs:
        for published, n in [(sp.shares_published, sp.shares), *sp.extra_shares]:
            rows.append(
                {
                    "symbol": sp.symbol,
                    "fiscalDateEnding": pd.Timestamp(published) - pd.Timedelta(days=30),
                    "reportedDate": pd.Timestamp(published),
                    "frequency": "semiannual",
                    "shares_outstanding": n,
                }
            )
    return pd.DataFrame(rows)


def make_master(specs: list[Spec]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": [sp.symbol for sp in specs],
            "name": [f"{sp.symbol} Ltd" for sp in specs],
            "sector": [sp.sector for sp in specs],
            "industry": [sp.industry for sp in specs],
            "security_type": [sp.security_type for sp in specs],
            "isin": None,
            "currency": "AUD",
            "listing_date": pd.NaT,
            "delisting_date": [
                pd.Timestamp(sp.last) if sp.last < "2022-12-30" else pd.NaT for sp in specs
            ],
            "is_delisted": [sp.last < "2022-12-30" for sp in specs],
            "first_price_date": [pd.Timestamp(sp.first) for sp in specs],
            "last_price_date": [pd.Timestamp(sp.last) for sp in specs],
        }
    )


def income_rows(
    symbol: str,
    halves: list[tuple[str, str, float]],
) -> pd.DataFrame:
    """``(period_end, reported, revenue)`` -> semiannual income rows in repo schema."""
    return pd.DataFrame(
        {
            "symbol": symbol,
            "fiscalDateEnding": [pd.Timestamp(p) for p, _, _ in halves],
            "reportedDate": [pd.Timestamp(r) for _, r, _ in halves],
            "frequency": "semiannual",
            "totalRevenue": [rev for _, _, rev in halves],
        }
    )


def small_pit(s: Settings) -> Settings:
    """Floors small enough for a few dozen synthetic names."""
    pit = s.universe.pit
    pit.exclude_top_n_by_mcap = 5
    pit.index_rank_buffer = 2
    pit.min_mcap_override = 1e8
    pit.min_adv_override = 1e5
    pit.min_price = 0.5
    pit.min_listing_days = 20
    pit.adv_lookback_days = 20
    pit.min_traded_days_frac = 0.8
    pit.max_days_since_trade = 3
    pit.min_eligible_names = 3
    return s


def core_specs() -> list[Spec]:
    """Five 'index' names, six investable mid caps and one name per failure reason."""
    big = [Spec(f"BIG{i}", price=20.0, shares=1.5e9 - i * 5e7, volume=1e6) for i in range(1, 6)]
    mid = [Spec(f"MID{i}", price=2.0, shares=2.5e8 - i * 1e7) for i in range(1, 7)]
    return [
        *big,
        *mid,
        Spec("SMALL", price=1.0, shares=5e7),  # market cap 5e7 < 1e8
        Spec("PENNY", price=0.30, shares=1e9),  # cap 3e8 but under the price floor
        Spec("ILLIQ", price=2.0, shares=2.2e8, volume=10_000.0),
        Spec("SPARSE", price=2.0, shares=2.1e8, zero_vol_every=2),
        Spec("SUSP", price=2.0, shares=2.05e8, last="2022-06-30"),
        Spec("NEWCO", price=2.0, shares=2.0e8, first="2022-11-21"),
        Spec("GONE", price=2.0, shares=1.95e8, last="2022-05-31"),
        Spec("ETF1", price=50.0, shares=1e9, security_type="ETF"),
    ]
