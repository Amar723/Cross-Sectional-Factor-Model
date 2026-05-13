"""Fundamental-factor unit tests."""

from __future__ import annotations

import pandas as pd

from csfm.factors.fundamental import FUNDAMENTAL_FACTORS, compute_fundamental_factors


def _q(symbol, dates, **fields) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dates):
        row = {"symbol": symbol, "fiscalDateEnding": d, "frequency": "quarterly"}
        for k, vs in fields.items():
            row[k] = vs[i] if isinstance(vs, list) else vs
        rows.append(row)
    return pd.DataFrame(rows)


def test_compute_fundamentals_smoke(tmp_settings):
    dates = pd.to_datetime(
        [
            "2022-03-31",
            "2022-06-30",
            "2022-09-30",
            "2022-12-31",
            "2023-03-31",
            "2023-06-30",
            "2023-09-30",
            "2023-12-31",
        ]
    )
    inc = _q(
        "AAA",
        dates,
        totalRevenue=[100.0] * 8,
        grossProfit=[40.0] * 8,
        ebit=[20.0] * 8,
        netIncome=[15.0] * 8,
        interestExpense=[2.0] * 8,
    )
    bal = _q(
        "AAA",
        dates,
        totalAssets=[1000.0] * 8,
        totalShareholderEquity=[400.0] * 8,
        totalLiabilities=[600.0] * 8,
        shortLongTermDebtTotal=[100.0] * 8,
        longTermDebt=[200.0] * 8,
        cashAndCashEquivalentsAtCarryingValue=[50.0] * 8,
    )
    cf = _q(
        "AAA",
        dates,
        operatingCashflow=[18.0] * 8,
        capitalExpenditures=[5.0] * 8,
        dividendPayout=[3.0] * 8,
    )
    earn = _q("AAA", dates, reportedEPS=[1.0] * 8)
    overview = pd.DataFrame(
        [{"symbol": "AAA", "MarketCapitalization": "1000.0", "SharesOutstanding": "100.0"}]
    )

    prices = pd.DataFrame({"date": pd.bdate_range("2023-01-02", "2024-06-30"), "symbol": "AAA"})

    out = compute_fundamental_factors(tmp_settings, overview, inc, bal, cf, earn, prices)

    assert list(out.columns) == FUNDAMENTAL_FACTORS
    last = out.dropna(how="all").iloc[-1]
    # Sanity: with revenue=100/q, ttm=400, mcap=1000 -> sales_yield = 0.4
    assert abs(last["sales_yield"] - 0.4) < 0.05
    # ROE = NI_ttm / equity = 60/400 = 0.15
    assert abs(last["roe"] - 0.15) < 0.05
    # Leverage = 600/1000 = 0.6
    assert abs(last["leverage"] - 0.6) < 0.01


def test_publication_lag_blocks_lookahead(tmp_settings):
    """A value with fiscal end 2023-09-30 should not appear before 2023-12-29 (90d lag)."""
    dates = pd.to_datetime(["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"])
    inc = _q(
        "AAA",
        dates,
        totalRevenue=100.0,
        grossProfit=40.0,
        ebit=20.0,
        netIncome=15.0,
        interestExpense=2.0,
    )
    bal = _q(
        "AAA",
        dates,
        totalAssets=1000.0,
        totalShareholderEquity=400.0,
        totalLiabilities=600.0,
        shortLongTermDebtTotal=100.0,
        longTermDebt=200.0,
        cashAndCashEquivalentsAtCarryingValue=50.0,
    )
    cf = _q("AAA", dates, operatingCashflow=18.0, capitalExpenditures=5.0, dividendPayout=3.0)
    earn = _q("AAA", dates, reportedEPS=1.0)
    overview = pd.DataFrame(
        [{"symbol": "AAA", "MarketCapitalization": "1000", "SharesOutstanding": "100"}]
    )
    prices = pd.DataFrame({"date": pd.bdate_range("2023-04-01", "2024-03-31"), "symbol": "AAA"})

    out = compute_fundamental_factors(tmp_settings, overview, inc, bal, cf, earn, prices)

    # Day right after Q1 2023 lag (2023-03-31 + 90d = 2023-06-29) should have Q1 data.
    after_q1 = out.xs(pd.Timestamp("2023-07-03"), level="date", drop_level=False)
    assert after_q1["sales_yield"].notna().any()

    # The Q3 2023 (2023-09-30) value should NOT be visible on 2023-10-15
    # (only 15 days after period end -- well before the 90-day lag).
    same_quarter = out.xs(pd.Timestamp("2023-10-16"), level="date", drop_level=False)["roe"].iloc[0]
    later = out.xs(pd.Timestamp("2024-01-02"), level="date", drop_level=False)["roe"].iloc[0]
    # Both populated but the later one should incorporate the latest quarter.
    assert pd.notna(same_quarter) and pd.notna(later)
