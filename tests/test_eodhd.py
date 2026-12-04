"""QSM-2: the EODHD adapter, tested on hand-written payloads and a fake HTTP session.

None of this touches the network and none of the payloads are real EODHD
responses; they follow the shapes in EODHD's public documentation. Whether the
live ASX feed matches them is exactly what ``csfm data audit`` has to settle.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
import requests

from csfm.data.asx.eodhd import (
    EodhdClient,
    EodhdError,
    EodhdNotFoundError,
    infer_period_months,
    parse_eod,
    parse_fundamentals,
    parse_symbol_list,
)
from csfm.data.asx.ingest import (
    ingest_fundamentals_eodhd,
    ingest_master_eodhd,
    ingest_prices_eodhd,
)
from csfm.data.asx.schema import PRICE_COLUMNS, WIDE_COLUMNS
from csfm.data.asx.universe import load_security_master
from csfm.data.store import load_prices, read_parquet_dataset

# ---------------------------------------------------------------------------
# payload builders
# ---------------------------------------------------------------------------


def stmt(entries: dict[str, dict[str, Any]], currency: str | None = "AUD") -> dict[str, Any]:
    block: dict[str, Any] = {"quarterly": {}, "yearly": {}}
    if currency:
        block["currency_symbol"] = currency
    for collection, rows in entries.items():
        block[collection] = rows
    return block


def fundamentals_payload(
    *,
    delisted: bool = False,
    filings: tuple[str, str, str] = ("2022-02-20", "2022-02-24", "2022-02-22"),
) -> dict[str, Any]:
    inc_f, bal_f, cf_f = filings
    h1_21 = "2021-12-31"
    h2_21 = "2021-06-30"
    fy_21 = "2021-06-30"
    return {
        "General": {
            "Name": "Example Ltd",
            "Type": "Common Stock",
            "ISIN": "AU000000EXA1",
            "CurrencyCode": "AUD",
            "GicSector": "Industrials",
            "GicSubIndustry": "Machinery",
            "IPODate": "2005-03-01",
            "IsDelisted": delisted,
        },
        "Financials": {
            "Income_Statement": stmt(
                {
                    "quarterly": {
                        h2_21: {"date": h2_21, "filing_date": "2021-08-25", "totalRevenue": "45.0"},
                        h1_21: {
                            "date": h1_21,
                            "filing_date": inc_f,
                            "totalRevenue": "50.0",
                            "grossProfit": "20.0",
                            "operatingIncome": "9.0",  # no 'ebit' key: the fallback is used
                            "netIncome": "6.0",
                            "interestExpense": "1.0",
                        },
                    },
                    "yearly": {
                        fy_21: {"date": fy_21, "filing_date": "2021-08-25", "totalRevenue": "95.0"}
                    },
                }
            ),
            "Balance_Sheet": stmt(
                {
                    "quarterly": {
                        h1_21: {
                            "date": h1_21,
                            "filing_date": bal_f,
                            "totalAssets": "300.0",
                            "totalStockholderEquity": "120.0",
                            "totalLiab": "180.0",
                            "shortTermDebt": "10.0",
                            "longTermDebt": "40.0",
                            "cash": "25.0",
                        },
                        h2_21: {"date": h2_21, "filing_date": "2021-08-25", "totalAssets": "280.0"},
                    }
                }
            ),
            "Cash_Flow": stmt(
                {
                    "quarterly": {
                        h1_21: {
                            "date": h1_21,
                            "filing_date": cf_f,
                            "totalCashFromOperatingActivities": "11.0",
                            "capitalExpenditures": "-3.0",
                            "dividendsPaid": "-2.0",
                        }
                    }
                }
            ),
        },
        "Earnings": {
            "History": {
                h1_21: {"date": h1_21, "reportDate": "2022-02-23", "epsActual": 0.12},
                h2_21: {"date": h2_21, "reportDate": "2021-08-25", "epsActual": 0.10},
            },
            "Annual": {fy_21: {"date": fy_21, "epsActual": 0.2}},
        },
        "outstandingShares": {
            "quarterly": {
                "0": {"date": "2021-12-31", "shares": 50_000_000},
                "1": {"date": "2021-06-30", "sharesMln": "49.5"},
            },
            "annual": {"0": {"date": "2021-06-30", "shares": 49_500_000}},
        },
    }


# ---------------------------------------------------------------------------
# symbol list and prices
# ---------------------------------------------------------------------------


def test_symbol_list_normalises_codes_and_marks_delisted():
    rows = [
        {"Code": "bhp.au", "Name": "BHP", "Type": "Common Stock", "Isin": "AU1", "Currency": "AUD"},
        {"Code": "XYZ", "Name": "Xyz ETF", "Type": " ETF "},
        {"Name": "no code"},
    ]
    df = parse_symbol_list(rows, delisted=True)
    assert df["symbol"].tolist() == ["BHP", "XYZ"]
    assert df["security_type"].tolist() == ["Common Stock", "ETF"]
    assert df["is_delisted"].all()
    assert df["isin"].iloc[0] == "AU1" and df["currency"].iloc[0] == "AUD"


def test_eod_keeps_raw_close_and_maps_the_adjusted_close():
    rows = [
        {
            "date": "2022-01-04",
            "open": 10,
            "high": 11,
            "low": 9,
            "close": 10.0,
            "adjusted_close": 9.5,
            "volume": 1000,
        },
        {
            "date": "2022-01-03",
            "open": 10,
            "high": 11,
            "low": 9,
            "close": 10.5,
            "adjusted_close": 10.0,
            "volume": 900,
        },
    ]
    df = parse_eod("bhp.au", rows)
    assert list(df.columns) == PRICE_COLUMNS
    assert df["symbol"].unique().tolist() == ["BHP"]
    row = df[df["date"] == pd.Timestamp("2022-01-04")].iloc[0]
    assert row["close"] == 10.0 and row["adj_close"] == 9.5 and row["volume"] == 1000


def test_eod_without_an_adjusted_close_falls_back_to_the_close():
    df = parse_eod("ABC", [{"date": "2022-01-03", "close": 2.0, "volume": 5}])
    assert df["adj_close"].iloc[0] == 2.0


def test_eod_with_no_rows_is_an_empty_price_frame():
    df = parse_eod("ABC", [])
    assert df.empty and list(df.columns) == PRICE_COLUMNS


def test_eod_drops_rows_a_backtest_cannot_use():
    rows = [
        {"date": "2022-01-03", "close": 2.0, "adjusted_close": 2.0, "volume": 5},
        {"date": "not-a-date", "close": 2.0, "adjusted_close": 2.0, "volume": 5},
        {"date": "2022-01-05", "close": None, "adjusted_close": None, "volume": 5},
    ]
    assert len(parse_eod("ABC", rows)) == 1


# ---------------------------------------------------------------------------
# cadence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ends, expected",
    [
        (["2021-03-31", "2021-06-30", "2021-09-30", "2021-12-31"], 3),
        (["2020-12-31", "2021-06-30", "2021-12-31", "2022-06-30"], 6),
        (["2019-12-31", "2020-12-31", "2021-12-31"], 6),  # year-long gaps: first halves only
        (["2021-12-31"], 3),
        ([], 3),
    ],
)
def test_cadence_is_inferred_from_period_end_spacing(ends, expected):
    assert infer_period_months([pd.Timestamp(e) for e in ends]) == expected


# ---------------------------------------------------------------------------
# fundamentals
# ---------------------------------------------------------------------------


def test_fundamentals_master_row():
    parsed = parse_fundamentals("exa.au", fundamentals_payload(delisted=True))
    m = parsed.master
    assert m["symbol"] == "EXA" and m["sector"] == "Industrials" and m["industry"] == "Machinery"
    assert m["security_type"] == "Common Stock" and m["currency"] == "AUD"
    assert m["is_delisted"] is True and m["listing_date"] == pd.Timestamp("2005-03-01")


def test_fundamentals_wide_has_the_canonical_columns_and_two_cadences():
    parsed = parse_fundamentals("EXA", fundamentals_payload())
    w = parsed.wide
    assert list(w.columns) == WIDE_COLUMNS
    assert parsed.cadence_months == 6
    assert sorted(w["period_months"].unique()) == [6, 12]
    assert (w["symbol"] == "EXA").all() and (w["currency"] == "AUD").all()


def test_report_date_is_the_latest_filing_across_the_three_statements():
    w = parse_fundamentals("EXA", fundamentals_payload()).wide
    h1 = w[(w["period_end"] == pd.Timestamp("2021-12-31")) & (w["period_months"] == 6)].iloc[0]
    assert h1["report_date"] == pd.Timestamp("2022-02-24")  # the balance sheet came last


def test_items_are_mapped_with_fallbacks_and_numeric_coercion():
    w = parse_fundamentals("EXA", fundamentals_payload()).wide
    h1 = w[(w["period_end"] == pd.Timestamp("2021-12-31")) & (w["period_months"] == 6)].iloc[0]
    assert h1["totalRevenue"] == 50.0 and h1["ebit"] == 9.0  # operatingIncome fallback
    assert h1["totalShareholderEquity"] == 120.0 and h1["shortLongTermDebtTotal"] == 10.0
    assert h1["cashAndCashEquivalentsAtCarryingValue"] == 25.0
    assert h1["operatingCashflow"] == 11.0 and h1["capitalExpenditures"] == -3.0
    assert np.isnan(w[w["period_months"] == 12]["grossProfit"].iloc[0])  # absent stays NaN


def test_eps_and_share_counts_attach_to_the_matching_period():
    w = parse_fundamentals("EXA", fundamentals_payload()).wide
    h1 = w[(w["period_end"] == pd.Timestamp("2021-12-31")) & (w["period_months"] == 6)].iloc[0]
    h2 = w[(w["period_end"] == pd.Timestamp("2021-06-30")) & (w["period_months"] == 6)].iloc[0]
    fy = w[w["period_months"] == 12].iloc[0]
    assert h1["reportedEPS"] == 0.12 and fy["reportedEPS"] == 0.2
    assert h1["shares_outstanding"] == 50_000_000
    assert h2["shares_outstanding"] == pytest.approx(49_500_000)  # from sharesMln
    assert fy["shares_outstanding"] == 49_500_000


def test_an_earnings_announcement_date_fills_a_missing_filing_date():
    p = fundamentals_payload()
    for name in ("Income_Statement", "Balance_Sheet", "Cash_Flow"):
        for e in p["Financials"][name]["quarterly"].values():
            e.pop("filing_date", None)
    w = parse_fundamentals("EXA", p).wide
    h1 = w[(w["period_end"] == pd.Timestamp("2021-12-31")) & (w["period_months"] == 6)].iloc[0]
    assert h1["report_date"] == pd.Timestamp("2022-02-23")


def test_a_filing_date_on_the_period_end_is_a_placeholder_and_the_announcement_wins():
    # what live EODHD ASX data looks like: filing_date == period end
    p = fundamentals_payload(filings=("2021-12-31", "2021-12-31", "2021-12-31"))
    w = parse_fundamentals("EXA", p).wide
    h1 = w[(w["period_end"] == pd.Timestamp("2021-12-31")) & (w["period_months"] == 6)].iloc[0]
    assert h1["report_date"] == pd.Timestamp("2022-02-23")


def test_a_full_year_takes_its_announcement_date_from_the_earnings_history():
    # live EODHD: Earnings.Annual has no reportDate, History has one for the year end
    p = fundamentals_payload()
    for name in ("Income_Statement", "Balance_Sheet", "Cash_Flow"):
        for e in p["Financials"][name]["yearly"].values():
            e["filing_date"] = e["date"]
    w = parse_fundamentals("EXA", p).wide
    fy = w[(w["period_end"] == pd.Timestamp("2021-06-30")) & (w["period_months"] == 12)].iloc[0]
    assert fy["report_date"] == pd.Timestamp("2021-08-25")


def test_no_filing_or_announcement_leaves_the_report_date_missing():
    p = fundamentals_payload()
    p["Earnings"] = {}
    for name in ("Income_Statement", "Balance_Sheet", "Cash_Flow"):
        for coll in ("quarterly", "yearly"):
            for e in (p["Financials"][name].get(coll) or {}).values():
                e.pop("filing_date", None)
    w = parse_fundamentals("EXA", p).wide
    assert w["report_date"].isna().all()


def test_a_period_ending_with_no_matching_share_count_is_left_missing():
    p = fundamentals_payload()
    p["outstandingShares"]["quarterly"] = {"0": {"date": "2019-12-31", "shares": 1}}
    w = parse_fundamentals("EXA", p).wide
    h1 = w[(w["period_end"] == pd.Timestamp("2021-12-31")) & (w["period_months"] == 6)].iloc[0]
    assert np.isnan(h1["shares_outstanding"])


def test_collections_given_as_lists_are_read_too():
    p = fundamentals_payload()
    q = p["Financials"]["Income_Statement"]["quarterly"]
    p["Financials"]["Income_Statement"]["quarterly"] = list(q.values())
    assert len(parse_fundamentals("EXA", p).wide) >= 2


@pytest.mark.parametrize("payload", [{}, {"General": {}}, {"Financials": None, "Earnings": None}])
def test_sparse_payloads_never_raise(payload):
    parsed = parse_fundamentals("EXA", payload)
    assert parsed.wide.empty and list(parsed.wide.columns) == WIDE_COLUMNS
    assert parsed.master["symbol"] == "EXA" and parsed.master["sector"] == "Unknown"
    assert parsed.master["is_delisted"] is None


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status: int = 200, body: Any = None):
        self.status_code = status
        self.content = json.dumps(body if body is not None else []).encode()


class FakeSession:
    def __init__(self, *responses: FakeResponse | Exception):
        self.queue = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float):
        self.calls.append((url, params))
        item = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fast_settings(asx_settings, monkeypatch):
    asx_settings.eodhd.min_interval_seconds = 0.0
    asx_settings.eodhd.retry_backoff_seconds = 0.0
    monkeypatch.setenv(asx_settings.eodhd.api_key_env, "test-token")
    return asx_settings


def test_eod_request_shape(fast_settings):
    session = FakeSession(FakeResponse(200, [{"date": "2022-01-03", "close": 1}]))
    client = EodhdClient(fast_settings, session)
    assert client.eod("BHP", "2020-01-01", "2020-12-31")[0]["close"] == 1
    url, params = session.calls[0]
    assert url == "https://eodhd.com/api/eod/BHP.AU"
    assert params["api_token"] == "test-token" and params["fmt"] == "json"
    assert params["from"] == "2020-01-01" and params["to"] == "2020-12-31"
    assert params["period"] == "d" and params["order"] == "a"


def test_symbol_list_and_fundamentals_endpoints(fast_settings):
    session = FakeSession(FakeResponse(200, [{"Code": "A"}]))
    client = EodhdClient(fast_settings, session)
    client.symbol_list(delisted=True)
    client.symbol_list(delisted=False)
    assert session.calls[0][0].endswith("/exchange-symbol-list/AU")
    assert session.calls[0][1]["delisted"] == 1 and session.calls[1][1]["delisted"] == 0
    session2 = FakeSession(FakeResponse(200, {"General": {}}))
    EodhdClient(fast_settings, session2).fundamentals("BHP")
    assert session2.calls[0][0].endswith("/v1.1/fundamentals/BHP.AU")


def test_exchange_code_is_configurable(fast_settings):
    fast_settings.eodhd.exchange_code = "XASX"
    session = FakeSession(FakeResponse(200, []))
    EodhdClient(fast_settings, session).eod("BHP")
    assert session.calls[0][0].endswith("/eod/BHP.XASX")


def test_responses_are_cached_on_disk(fast_settings):
    session = FakeSession(FakeResponse(200, [{"date": "2022-01-03", "close": 1}]))
    client = EodhdClient(fast_settings, session)
    client.eod("BHP", "2020-01-01", "2020-12-31")
    client.eod("BHP", "2020-01-01", "2020-12-31")
    assert len(session.calls) == 1
    EodhdClient(fast_settings, session).eod("BHP", "2020-01-01", "2020-12-31")  # a new process
    assert len(session.calls) == 1


def test_a_stale_cache_entry_is_refetched(fast_settings):
    session = FakeSession(FakeResponse(200, [{"date": "2022-01-03", "close": 1}]))
    client = EodhdClient(fast_settings, session)
    client.eod("BHP")
    cached = next(Path(fast_settings.data.cache_dir).rglob("*.json"))
    old = time.time() - 86400 * (fast_settings.eodhd.cache_ttl_days + 1)
    os.utime(cached, (old, old))
    client.eod("BHP")
    assert len(session.calls) == 2


def test_rate_limits_are_retried(fast_settings):
    session = FakeSession(FakeResponse(429), FakeResponse(503), FakeResponse(200, [{"close": 1}]))
    assert EodhdClient(fast_settings, session).eod("BHP") == [{"close": 1}]
    assert len(session.calls) == 3


def test_network_errors_are_retried(fast_settings):
    session = FakeSession(requests.ConnectionError("reset"), FakeResponse(200, [{"close": 1}]))
    assert EodhdClient(fast_settings, session).eod("BHP") == [{"close": 1}]


def test_persistent_failure_gives_up_after_the_configured_attempts(fast_settings):
    session = FakeSession(FakeResponse(500))
    with pytest.raises(EodhdError, match="gave up"):
        EodhdClient(fast_settings, session).eod("BHP")
    assert len(session.calls) == fast_settings.eodhd.retry_attempts


@pytest.mark.parametrize("status", [404, 422])
def test_404_is_not_found_and_is_not_retried(fast_settings, status):
    session = FakeSession(FakeResponse(status))
    with pytest.raises(EodhdNotFoundError):
        EodhdClient(fast_settings, session).eod("NOPE")
    assert len(session.calls) == 1


@pytest.mark.parametrize("status", [401, 402, 403])
def test_auth_and_plan_errors_fail_fast_with_a_clear_error(fast_settings, status):
    session = FakeSession(FakeResponse(status))
    with pytest.raises(EodhdError, match="API key and plan") as err:
        EodhdClient(fast_settings, session).fundamentals("BHP")
    assert not isinstance(err.value, EodhdNotFoundError)
    assert len(session.calls) == 1


def test_a_missing_api_key_is_reported_before_any_request(asx_settings, monkeypatch, tmp_path):
    monkeypatch.delenv(asx_settings.eodhd.api_key_env, raising=False)
    monkeypatch.setattr("csfm.config._project_root", lambda: tmp_path)  # ignore a real .env
    session = FakeSession(FakeResponse(200, []))
    with pytest.raises(EodhdError, match=asx_settings.eodhd.api_key_env):
        EodhdClient(asx_settings, session).eod("BHP")
    assert session.calls == []


def test_a_failed_request_is_not_cached(fast_settings):
    session = FakeSession(FakeResponse(404))
    client = EodhdClient(fast_settings, session)
    with pytest.raises(EodhdNotFoundError):
        client.eod("NOPE")
    assert not list(Path(fast_settings.data.cache_dir).rglob("*.json"))


# ---------------------------------------------------------------------------
# ingest with a fake client
# ---------------------------------------------------------------------------


def bars(first: str, last: str, close: float = 2.0, adj: float | None = None) -> list[dict]:
    days = pd.bdate_range(first, last)
    return [
        {
            "date": d.strftime("%Y-%m-%d"),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "adjusted_close": close if adj is None else adj,
            "volume": 1000,
        }
        for d in days
    ]


class FakeClient:
    """Stands in for EodhdClient: the same three methods, canned data."""

    ACTIVE: ClassVar[list[dict[str, str]]] = [
        {"Code": "AAA", "Name": "Alpha", "Type": "Common Stock"},
        {"Code": "ETF1", "Name": "Index fund", "Type": "ETF"},
        {"Code": "REU", "Name": "Reused (new)", "Type": "Common Stock"},
    ]
    DELISTED: ClassVar[list[dict[str, str]]] = [
        {"Code": "OLD", "Name": "Old Co", "Type": "Common Stock"},
        {"Code": "REU", "Name": "Reused (old)", "Type": "Common Stock"},
    ]

    def __init__(self):
        self.eod_calls: list[str] = []
        self.series = {
            "AAA": bars("2022-01-03", "2022-12-30"),
            "OLD": bars("2022-01-03", "2022-03-31"),
            "REU": bars("2022-01-03", "2022-12-30"),
            "ETF1": bars("2022-01-03", "2022-12-30"),
        }

    def symbol_list(self, delisted: bool):
        return self.DELISTED if delisted else self.ACTIVE

    def eod(self, code, start=None, end=None):
        self.eod_calls.append(code)
        if code not in self.series:
            raise EodhdNotFoundError(code)
        return self.series[code]

    def fundamentals(self, code):
        if code != "AAA":
            raise EodhdNotFoundError(code)
        return fundamentals_payload()


def test_master_ingest_flags_delisted_names_and_keeps_the_active_duplicate(asx_settings):
    n = ingest_master_eodhd(asx_settings, FakeClient())
    m = load_security_master(asx_settings).set_index("symbol")
    assert n == 4 and set(m.index) == {"AAA", "ETF1", "REU", "OLD"}
    assert bool(m.loc["OLD", "is_delisted"]) is True and bool(m.loc["AAA", "is_delisted"]) is False
    assert m.loc["REU", "name"] == "Reused (new)"


def test_price_ingest_skips_funds_and_derives_the_delisting_date_from_prices(asx_settings):
    client = FakeClient()
    ingest_master_eodhd(asx_settings, client)
    n = ingest_prices_eodhd(asx_settings, start="2022-01-01", end="2022-12-31", client=client)
    assert "ETF1" not in client.eod_calls
    assert n == 3
    px = load_prices(asx_settings)
    assert set(px["symbol"]) == {"AAA", "OLD", "REU"}
    m = load_security_master(asx_settings).set_index("symbol")
    assert pd.Timestamp(m.loc["OLD", "delisting_date"]) == pd.Timestamp("2022-03-31")
    assert bool(m.loc["OLD", "is_delisted"]) is True
    assert pd.isna(m.loc["AAA", "delisting_date"]) and bool(m.loc["AAA", "is_delisted"]) is False
    assert pd.Timestamp(m.loc["AAA", "first_price_date"]) == pd.Timestamp("2022-01-03")


def test_price_ingest_is_idempotent(asx_settings):
    client = FakeClient()
    ingest_master_eodhd(asx_settings, client)
    ingest_prices_eodhd(asx_settings, start="2022-01-01", end="2022-12-31", client=client)
    first = len(load_prices(asx_settings))
    ingest_prices_eodhd(asx_settings, start="2022-01-01", end="2022-12-31", client=client)
    assert len(load_prices(asx_settings)) == first


def test_price_ingest_needs_a_security_master_first(asx_settings):
    with pytest.raises(RuntimeError, match="asx-master"):
        ingest_prices_eodhd(asx_settings, client=FakeClient())


def test_price_ingest_limit(asx_settings):
    client = FakeClient()
    ingest_master_eodhd(asx_settings, client)
    ingest_prices_eodhd(asx_settings, limit=1, start="2022-01-01", end="2022-12-31", client=client)
    assert client.eod_calls == ["AAA", asx_settings.eodhd.benchmark_code]


def test_a_limited_rerun_keeps_the_spans_of_symbols_it_did_not_fetch(asx_settings):
    client = FakeClient()
    ingest_master_eodhd(asx_settings, client)
    ingest_prices_eodhd(asx_settings, start="2022-01-01", end="2022-12-31", client=client)
    ingest_prices_eodhd(asx_settings, limit=1, start="2022-01-01", end="2022-12-31", client=client)
    m = load_security_master(asx_settings).set_index("symbol")
    assert pd.Timestamp(m.loc["OLD", "delisting_date"]) == pd.Timestamp("2022-03-31")
    assert bool(m.loc["OLD", "is_delisted"]) is True


def test_the_benchmark_is_stored_under_its_symbol_but_not_added_to_the_master(asx_settings):
    client = FakeClient()
    client.series[asx_settings.eodhd.benchmark_code] = bars("2022-01-03", "2022-12-30")
    ingest_master_eodhd(asx_settings, client)
    ingest_prices_eodhd(asx_settings, start="2022-01-01", end="2022-12-31", client=client)
    bench = asx_settings.universe.benchmark_symbol
    assert bench in set(load_prices(asx_settings)["symbol"])
    assert bench not in set(load_security_master(asx_settings)["symbol"])


def test_fundamentals_ingest_end_to_end_with_a_derived_second_half(asx_settings):
    client = FakeClient()
    ingest_master_eodhd(asx_settings, client)
    ingest_fundamentals_eodhd(asx_settings, client=client)
    base = Path(asx_settings.data.fundamentals_dir)
    income = read_parquet_dataset(base / "income")
    assert set(income["symbol"]) == {"AAA"}
    assert {"semiannual", "annual"} <= set(income["frequency"])
    # the report date, not the period end, is what the factor pipeline will use
    h1 = income[
        (income["frequency"] == "semiannual") & (income["fiscalDateEnding"] == "2021-12-31")
    ]
    assert pd.Timestamp(h1["reportedDate"].iloc[0]) == pd.Timestamp("2022-02-24")
    assert len(read_parquet_dataset(base / "shares")) > 0
    # sector from the fundamentals General block lands in the master
    m = load_security_master(asx_settings).set_index("symbol")
    assert m.loc["AAA", "sector"] == "Industrials"


def test_fundamentals_ingest_is_idempotent(asx_settings):
    client = FakeClient()
    ingest_master_eodhd(asx_settings, client)
    ingest_fundamentals_eodhd(asx_settings, client=client)
    base = Path(asx_settings.data.fundamentals_dir)
    n = {
        k: len(read_parquet_dataset(base / k)) for k in ("income", "balance", "cashflow", "shares")
    }
    ingest_fundamentals_eodhd(asx_settings, client=client)
    assert n == {k: len(read_parquet_dataset(base / k)) for k in n}
