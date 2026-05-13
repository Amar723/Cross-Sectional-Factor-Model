"""Universe construction unit tests (no network)."""

from __future__ import annotations

import pandas as pd

from csfm.data.universe import _replay_sp500_membership, expand_to_daily


def test_replay_membership_handles_no_changes():
    current = pd.DataFrame(
        {
            "symbol": ["A", "B"],
            "name": ["a", "b"],
            "sector": ["Tech", "Health"],
            "industry": ["", ""],
        }
    )
    changes = pd.DataFrame(columns=["date", "action", "symbol"])
    out = _replay_sp500_membership(
        current, changes, pd.Timestamp("2010-01-01"), pd.Timestamp("2025-12-31")
    )
    assert set(out["symbol"]) == {"A", "B"}
    assert (out["start_date"] == pd.Timestamp("2010-01-01")).all()


def test_replay_membership_with_add_remove():
    current = pd.DataFrame({"symbol": ["A"], "name": ["a"], "sector": ["Tech"], "industry": [""]})
    changes = pd.DataFrame(
        [
            {"date": pd.Timestamp("2015-01-01"), "action": "add", "symbol": "A"},
            {"date": pd.Timestamp("2014-12-31"), "action": "remove", "symbol": "B"},
            {"date": pd.Timestamp("2010-06-01"), "action": "add", "symbol": "B"},
        ]
    )
    out = _replay_sp500_membership(
        current, changes, pd.Timestamp("2010-01-01"), pd.Timestamp("2025-12-31")
    )
    a_rows = out[out["symbol"] == "A"]
    assert len(a_rows) >= 1
    assert (a_rows["sector"] == "Tech").all()


def test_expand_to_daily():
    universe = pd.DataFrame(
        [
            {
                "symbol": "A",
                "start_date": pd.Timestamp("2024-01-02"),
                "end_date": pd.Timestamp("2024-01-05"),
                "sector": "Tech",
            },
            {
                "symbol": "B",
                "start_date": pd.Timestamp("2024-01-04"),
                "end_date": pd.Timestamp("2024-01-08"),
                "sector": "Health",
            },
        ]
    )
    cal = pd.bdate_range("2024-01-02", "2024-01-08")
    daily = expand_to_daily(universe, cal)
    assert daily[daily["symbol"] == "A"].shape[0] == 4  # 2,3,4,5
    assert daily[daily["symbol"] == "B"].shape[0] == 3  # 4,5,8 (Mon)
    assert set(daily.columns) == {"date", "symbol", "sector"}
