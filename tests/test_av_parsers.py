"""Alpha Vantage JSON parser tests with synthetic payloads."""

from __future__ import annotations

import pandas as pd

from csfm.data.alpha_vantage_client import (
    parse_balance_sheet,
    parse_cash_flow,
    parse_earnings,
    parse_income_statement,
    parse_insider,
    parse_news_sentiment,
    parse_overview,
)


def test_overview_parser():
    payload = {
        "Symbol": "AAPL",
        "Name": "Apple",
        "Sector": "Tech",
        "MarketCapitalization": "3000000000000",
    }
    df = parse_overview("AAPL", payload)
    assert len(df) == 1
    assert df.loc[0, "symbol"] == "AAPL"
    assert df.loc[0, "Sector"] == "Tech"


def test_overview_parser_empty():
    assert parse_overview("X", {}).empty


def test_income_statement_parser():
    payload = {
        "annualReports": [
            {"fiscalDateEnding": "2023-09-30", "totalRevenue": "100000", "netIncome": "20000"}
        ],
        "quarterlyReports": [
            {"fiscalDateEnding": "2024-06-30", "totalRevenue": "30000", "netIncome": "5000"}
        ],
    }
    df = parse_income_statement("AAPL", payload)
    assert df["statement"].unique().tolist() == ["income"]
    assert set(df["frequency"]) == {"annual", "quarterly"}
    assert (df["totalRevenue"] > 0).all()


def test_balance_and_cashflow_parsers_share_schema():
    bal = parse_balance_sheet(
        "X", {"annualReports": [{"fiscalDateEnding": "2023-12-31", "totalAssets": "10"}]}
    )
    cf = parse_cash_flow(
        "X", {"annualReports": [{"fiscalDateEnding": "2023-12-31", "operatingCashflow": "5"}]}
    )
    assert bal["statement"].iloc[0] == "balance"
    assert cf["statement"].iloc[0] == "cashflow"


def test_earnings_parser_combines_annual_and_quarterly():
    payload = {
        "annualEarnings": [{"fiscalDateEnding": "2023-09-30", "reportedEPS": "6.0"}],
        "quarterlyEarnings": [
            {
                "fiscalDateEnding": "2024-06-30",
                "reportedDate": "2024-08-01",
                "reportedEPS": "1.5",
                "estimatedEPS": "1.4",
                "surprise": "0.1",
                "surprisePercentage": "7.14",
            }
        ],
    }
    df = parse_earnings("AAPL", payload)
    assert len(df) == 2
    assert pd.notna(df["reportedEPS"]).all()


def test_news_sentiment_parser():
    payload = {
        "feed": [
            {
                "title": "Tesla beats earnings",
                "time_published": "20240801T120000",
                "source": "WSJ",
                "overall_sentiment_score": "0.4",
                "overall_sentiment_label": "Bullish",
                "ticker_sentiment": [
                    {
                        "ticker": "TSLA",
                        "ticker_sentiment_score": "0.6",
                        "ticker_sentiment_label": "Bullish",
                        "relevance_score": "0.9",
                    }
                ],
            }
        ]
    }
    df = parse_news_sentiment("TSLA", payload)
    assert len(df) == 1
    assert df.loc[0, "ticker_sentiment_score"] == 0.6
    assert df.loc[0, "relevance_score"] == 0.9


def test_insider_parser():
    payload = {
        "data": [
            {
                "transaction_date": "2024-08-01",
                "executive": "Elon Musk",
                "executive_title": "CEO",
                "security_type": "Common Stock",
                "acquisition_or_disposal": "A",
                "shares": "1000",
                "share_price": "200",
            }
        ]
    }
    df = parse_insider("TSLA", payload)
    assert len(df) == 1
    assert df.loc[0, "shares"] == 1000
    assert df.loc[0, "share_price"] == 200
