"""yfinance panel normalisation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.data.yfinance_client import _normalise_panel


def _fake_yf_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", "2024-01-10")
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    syms = ["AAA", "BBB"]
    cols = pd.MultiIndex.from_product([fields, syms])
    data = np.tile(
        np.arange(1, len(dates) + 1).reshape(-1, 1), (1, len(fields) * len(syms))
    ).astype(float)
    df = pd.DataFrame(data, index=dates, columns=cols)
    df.index.name = "Date"
    return df


def test_normalise_wide_panel_to_long():
    panel = _fake_yf_panel()
    df = _normalise_panel(panel, ["AAA", "BBB"])
    assert set(df.columns) >= {"date", "symbol", "open", "close", "adj_close", "volume"}
    assert set(df["symbol"].unique()) == {"AAA", "BBB"}
    assert df["date"].dtype.kind == "M"
    assert (df["close"] > 0).all()


def test_normalise_handles_empty():
    df = _normalise_panel(pd.DataFrame(), [])
    assert df.empty
