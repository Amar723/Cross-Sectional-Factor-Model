"""TFT windowing helpers (no torch required)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.ml.tft import build_windows, mcap_buckets_from_log_mcap


def _panel(n_dates: int = 100, n_syms: int = 5):
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    rng = np.random.default_rng(0)
    rows = []
    for sym in (f"S{i:02d}" for i in range(n_syms)):
        for d in dates:
            rows.append(
                {"date": d, "symbol": sym, "x1": rng.standard_normal(), "x2": rng.standard_normal()}
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index(level=["symbol", "date"])
    X = df[["x1", "x2"]]
    y = pd.Series(rng.standard_normal(len(df)), index=df.index, name="y")
    sectors = pd.Series(
        {
            s: ("Tech" if i % 2 == 0 else "Health")
            for i, s in enumerate(f"S{j:02d}" for j in range(n_syms))
        }
    )
    mcap = pd.Series(
        {s: ("a" if i < 2 else "b") for i, s in enumerate(f"S{j:02d}" for j in range(n_syms))}
    )
    return X, y, sectors, mcap


def test_build_windows_shapes_match_lookback():
    X, y, sec, mc = _panel(n_dates=50, n_syms=4)
    ws = build_windows(X, y, sec, mc, lookback=20)
    assert ws.X.ndim == 3
    assert ws.X.shape[1] == 20
    assert ws.X.shape[2] == X.shape[1]
    assert ws.X.shape[0] == ws.y.shape[0] == ws.static.shape[0]


def test_build_windows_skips_insufficient_history():
    X, y, sec, mc = _panel(n_dates=10, n_syms=4)
    ws = build_windows(X, y, sec, mc, lookback=30)
    assert ws.X.shape[0] == 0


def test_static_features_are_integer_ids():
    X, y, sec, mc = _panel(n_dates=40, n_syms=4)
    ws = build_windows(X, y, sec, mc, lookback=10)
    assert ws.static.dtype.kind == "i"
    assert ws.static.shape[1] == 2


def test_mcap_buckets_assignment():
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=5), [f"S{i:02d}" for i in range(20)]],
        names=["date", "symbol"],
    )
    log_mcap = pd.Series(
        np.log(np.linspace(1e8, 1e12, 20)).repeat(5),
        index=pd.MultiIndex.from_product(
            [[f"S{i:02d}" for i in range(20)], pd.bdate_range("2024-01-02", periods=5)],
            names=["symbol", "date"],
        ).swaplevel(),
    )
    log_mcap = log_mcap.reindex(idx)
    buckets = mcap_buckets_from_log_mcap(log_mcap, n_buckets=4)
    # 20 distinct symbols -> 4 buckets -> 5 symbols per bucket
    assert buckets.value_counts().iloc[0] == 5
