"""News + insider factor unit tests."""

from __future__ import annotations

import pandas as pd

from csfm.factors.sentiment import (
    SENTIMENT_FACTORS,
    compute_insider_factors,
    compute_news_factors,
)


def test_news_factors_basic_signal():
    dates = pd.bdate_range("2024-01-02", "2024-04-30")
    prices = pd.DataFrame({"date": dates, "symbol": "AAA"})
    news = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "time_published": pd.Timestamp("2024-02-15", tz="UTC"),
                "ticker_sentiment_score": 0.5,
                "relevance_score": 0.9,
            },
            {
                "symbol": "AAA",
                "time_published": pd.Timestamp("2024-02-16", tz="UTC"),
                "ticker_sentiment_score": 0.6,
                "relevance_score": 0.8,
            },
        ]
    )
    out = compute_news_factors(news, prices)
    assert set(out.columns) >= set(SENTIMENT_FACTORS[:6])
    # Right after the news, 7d mean should reflect the sentiment.
    after = out.xs(pd.Timestamp("2024-02-20"), level="date", drop_level=False)
    assert after["news_sent_mean_7d"].iloc[0] > 0


def test_insider_net_buy_positive_for_acquisition():
    dates = pd.bdate_range("2024-01-02", "2024-03-31")
    prices = pd.DataFrame({"date": dates, "symbol": "AAA"})
    insider = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "transaction_date": pd.Timestamp("2024-02-15"),
                "executive": "CEO",
                "executive_title": "CEO",
                "security_type": "Common Stock",
                "acquisition_or_disposal": "A",
                "shares": 1000.0,
                "share_price": 100.0,
            }
        ]
    )
    out = compute_insider_factors(insider, prices)
    after = out.xs(pd.Timestamp("2024-02-20"), level="date", drop_level=False)
    assert after["insider_net_buy_30d"].iloc[0] == 100_000.0  # 1000 * 100


def test_insider_net_buy_negative_for_disposal():
    dates = pd.bdate_range("2024-01-02", "2024-03-31")
    prices = pd.DataFrame({"date": dates, "symbol": "AAA"})
    insider = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "transaction_date": pd.Timestamp("2024-02-15"),
                "executive": "CEO",
                "executive_title": "CEO",
                "security_type": "Common Stock",
                "acquisition_or_disposal": "D",
                "shares": 500.0,
                "share_price": 100.0,
            }
        ]
    )
    out = compute_insider_factors(insider, prices)
    after = out.xs(pd.Timestamp("2024-02-20"), level="date", drop_level=False)
    assert after["insider_net_buy_30d"].iloc[0] == -50_000.0


def test_insider_empty_returns_nan_panel():
    dates = pd.bdate_range("2024-01-02", "2024-01-10")
    prices = pd.DataFrame({"date": dates, "symbol": "AAA"})
    out = compute_insider_factors(pd.DataFrame(), prices)
    assert out.shape[0] == len(dates)
    assert out.isna().all().all()
