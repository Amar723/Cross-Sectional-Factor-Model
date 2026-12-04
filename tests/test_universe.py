"""Universe construction unit tests (no network)."""

from __future__ import annotations

import pandas as pd

from csfm.data.universe import expand_to_daily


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
