"""ASX fund execution and cost-aware stock-selection tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.config import FundCfg
from csfm.portfolio.fund import select_cost_aware_book
from csfm.portfolio.fund_execution import execute_weight_orders


def test_two_million_dollar_order_cannot_fill_without_enough_asx_volume():
    f = FundCfg(nav=50_000_000, liquidity_days=10, liquidity_participation=0.20)
    sessions = pd.bdate_range("2025-01-06", periods=12)
    price = pd.DataFrame({"THIN": 2.0}, index=sessions)
    # A$500k a day permits only A$100k a day.  Ten sessions can fill A$1m,
    # not the requested A$2m (4% of this fund).
    value = pd.DataFrame({"THIN": 500_000.0}, index=sessions)
    result = execute_weight_orders(
        pd.Series({"THIN": 0.04}),
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        price,
        value,
        pd.Series({"THIN": 20.0}),
        pd.Series({"THIN": 0.02}),
        f,
    )
    order = result.orders.iloc[0]
    assert np.isclose(order["requested_notional"], 2_000_000)
    assert np.isclose(order["filled_notional"], 1_000_000)
    assert np.isclose(order["unfilled_notional"], 1_000_000)
    assert order["status"] == "expired"
    assert len(result.fills) == 10
    assert (result.fills["participation"] <= 0.20 + 1e-12).all()


def _selection_inputs():
    keep = [f"H{i:02d}" for i in range(25)]
    ranks = pd.Series(
        {**{symbol: i + 1 for i, symbol in enumerate(keep)}, "NEW": 19.0, "CHEAP": 20.0}
    )
    current = pd.Series(0.036, index=keep)
    expected = pd.Series(0.10, index=ranks.index)
    adv = pd.Series(100_000_000.0, index=ranks.index)
    vol = pd.Series(0.02, index=ranks.index)
    spread = pd.Series(20.0, index=ranks.index)
    return keep, ranks, current, expected, adv, vol, spread


def test_marginally_better_stock_does_not_replace_an_existing_holding():
    keep, ranks, current, expected, adv, vol, spread = _selection_inputs()
    expected["NEW"] = 0.101
    book, decisions = select_cost_aware_book(
        keep, ranks, current, expected, adv, vol, spread, FundCfg()
    )
    decision = next(row for row in decisions if row["candidate"] == "NEW")
    assert decision["decision"] == "reject_replacement"
    assert "NEW" not in book
    assert decision["expected_benefit"] <= decision["required_benefit"]


def test_meaningfully_better_stock_can_pay_for_the_replacement():
    keep, ranks, current, expected, adv, vol, spread = _selection_inputs()
    expected["NEW"] = 0.40
    book, decisions = select_cost_aware_book(
        keep, ranks, current, expected, adv, vol, spread, FundCfg()
    )
    decision = next(row for row in decisions if row["candidate"] == "NEW")
    assert decision["decision"] == "replace"
    assert "NEW" in book and decision["incumbent"] not in book


def test_entry_choice_uses_expected_return_after_estimated_trading_cost():
    keep, ranks, current, expected, adv, vol, spread = _selection_inputs()
    keep = keep[:-1]  # one genuine vacancy
    current = current.reindex(keep)
    expected["NEW"], expected["CHEAP"] = 0.12, 0.115
    adv["NEW"] = 100_000.0
    adv["CHEAP"] = 100_000_000.0
    book, decisions = select_cost_aware_book(
        keep, ranks, current, expected, adv, vol, spread, FundCfg()
    )
    first_entry = next(row for row in decisions if row["decision"] == "enter_vacancy")
    assert first_entry["candidate"] == "CHEAP"
    assert "CHEAP" in book
