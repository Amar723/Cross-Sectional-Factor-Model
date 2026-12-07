"""EDGAR companyfacts parsing + point-in-time availability."""

from __future__ import annotations

import pandas as pd

from csfm.data.edgar import parse_companyfacts
from csfm.factors.fundamental import compute_fundamental_factors


def _f(start, end, val, filed, form="10-Q", accn=None):
    d = {"end": end, "val": val, "filed": filed, "form": form, "accn": accn or filed}
    if start:
        d["start"] = start
    return d


# FY = calendar year. Q1..Q3 10-Qs, FY in 10-K.
FILED = {"Q1": "2023-05-05", "Q2": "2023-08-04", "Q3": "2023-11-03", "FY": "2024-02-20"}
PAYLOAD = {
    "facts": {
        "us-gaap": {
            "Assets": {
                "units": {
                    "USD": [
                        _f(None, "2023-03-31", 1000, FILED["Q1"]),
                        _f(None, "2023-06-30", 1100, FILED["Q2"]),
                        _f(None, "2023-09-30", 1200, FILED["Q3"]),
                        _f(None, "2023-12-31", 1300, FILED["FY"], "10-K"),
                    ]
                }
            },
            # Revenue: direct 3M values each quarter + FY; Q4 must be FY - 9M YTD.
            "Revenues": {
                "units": {
                    "USD": [
                        _f("2023-01-01", "2023-03-31", 100, FILED["Q1"]),
                        _f("2023-04-01", "2023-06-30", 110, FILED["Q2"]),
                        _f("2023-01-01", "2023-06-30", 210, FILED["Q2"]),
                        _f("2023-07-01", "2023-09-30", 120, FILED["Q3"]),
                        _f("2023-01-01", "2023-09-30", 330, FILED["Q3"]),
                        _f("2023-01-01", "2023-12-31", 460, FILED["FY"], "10-K"),
                        # restatement filed a year later must NOT replace the original
                        _f("2023-01-01", "2023-03-31", 999, "2024-05-03"),
                    ]
                }
            },
            # Cash flow is YTD only in 10-Qs.
            "NetCashProvidedByUsedInOperatingActivities": {
                "units": {
                    "USD": [
                        _f("2023-01-01", "2023-03-31", 10, FILED["Q1"]),
                        _f("2023-01-01", "2023-06-30", 25, FILED["Q2"]),
                        _f("2023-01-01", "2023-09-30", 45, FILED["Q3"]),
                        _f("2023-01-01", "2023-12-31", 70, FILED["FY"], "10-K"),
                    ]
                }
            },
        },
        "dei": {
            "EntityCommonStockSharesOutstanding": {
                "units": {
                    "shares": [
                        _f(None, "2023-04-28", 50, FILED["Q1"]),
                        _f(None, "2023-07-28", 50, FILED["Q2"]),
                        _f(None, "2023-10-27", 50, FILED["Q3"]),
                        _f(None, "2024-02-10", 100, FILED["FY"], "10-K"),
                    ]
                }
            }
        },
    }
}
SPLITS = pd.Series([2.0], index=pd.DatetimeIndex(["2024-01-15"]))  # 2-for-1 between Q3 and FY


def test_parse_companyfacts_quarters_and_pit():
    t = parse_companyfacts("AAA", PAYLOAD, SPLITS)
    inc = t["income"].set_index("fiscalDateEnding")
    assert inc["totalRevenue"].tolist() == [
        100,
        110,
        120,
        130,
    ]  # Q4 = 460 - 330; restatement ignored
    assert inc.loc["2023-12-31", "filed"] == pd.Timestamp(FILED["FY"])

    cf = t["cashflow"].set_index("fiscalDateEnding")
    assert cf["operatingCashflow"].tolist() == [10, 15, 20, 25]  # differenced YTD

    bal = t["balance"].set_index("fiscalDateEnding")
    # pre-split 50 shares == 100 in today's basis; post-split filing already 100
    assert bal["sharesOutstanding"].tolist() == [100, 100, 100, 100]
    assert set(t) == {"income", "balance", "cashflow", "earnings", "overview"}


def test_filed_date_gates_availability(tmp_settings):
    t = parse_companyfacts("AAA", PAYLOAD, SPLITS)
    prices = pd.DataFrame({"date": pd.bdate_range("2023-01-02", "2024-06-28"), "symbol": "AAA"})
    prices["close"] = 10.0
    out = compute_fundamental_factors(
        tmp_settings, t["overview"], t["income"], t["balance"], t["cashflow"], t["earnings"], prices
    )
    asset_turn = out.xs("AAA", level="symbol")["asset_turnover"]
    # Q2 row (first with 2 quarters for TTM) is filed 2023-08-04 -> usable from 2023-08-07 (Mon).
    assert pd.isna(asset_turn.loc["2023-08-04"])
    assert pd.notna(asset_turn.loc["2023-08-07"])
    # value factor uses PIT mcap = 100 shares x $10
    sy = out.xs("AAA", level="symbol")["sales_yield"].loc["2023-08-07"]
    assert abs(sy - 210 / 1000) < 1e-9
