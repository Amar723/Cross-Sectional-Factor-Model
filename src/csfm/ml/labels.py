"""Forward-return labels with cross-sectional demean and winsorisation.

A label at date ``t`` for symbol ``s`` is the 5-day forward log return
(``close_{t+5} / close_t``) minus the cross-sectional mean of all symbols
on date ``t``. Winsorised at ``label.winsorize_pct``.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from ..config import Settings

STALE_DAYS = 30  # a series ending this long before the data does is a delisting (as in ingest)


def compute_forward_returns(
    prices: pd.DataFrame,
    horizon: int = 5,
    delisting_return: float | None = None,
    delisting_returns: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Forward log return per (date, symbol) over ``horizon`` days of the market calendar.

    value = log(adj_close_{t+horizon} / adj_close_t), where the calendar is every date
    any symbol traded, so a stock's own missing days don't stretch its horizon. A
    trading halt inside the window carries the last price forward.

    A stock that stops trading for good inside the window (its series ends more than
    ``STALE_DAYS`` before the data does) is the survivorship trap: without
    ``delisting_return`` its return is NaN, so models never learn from the names about
    to die. With it, the return is the last traded price plus ``log(1 + delisting_return)``.
    Returns a long-format DataFrame indexed (date, symbol), one row per input price.
    """
    px = prices[["date", "symbol", "adj_close"]].drop_duplicates(["date", "symbol"], keep="last")
    wide = px.pivot(index="date", columns="symbol", values="adj_close").sort_index()  # noqa: PD010
    cal = pd.DatetimeIndex(wide.index)
    # last traded date per symbol (every column has one: it came from a price row)
    last = np.asarray(wide.notna().iloc[::-1].idxmax(), dtype="datetime64[ns]")
    days = np.asarray(cal, dtype="datetime64[ns]")
    alive = pd.DataFrame(days[:, None] <= last[None, :], index=wide.index, columns=wide.columns)
    end_alive = alive.shift(-horizon, fill_value=False)
    fwd = cast(pd.DataFrame, np.log(wide.ffill().shift(-horizon) / wide))  # NaN past calendar end
    died = (last < days[-1] - np.timedelta64(STALE_DAYS, "D"))[None, :]
    terminal = np.array(
        [(delisting_returns or {}).get(str(symbol), delisting_return) for symbol in wide.columns],
        dtype=object,
    )
    known = np.array([value is not None and np.isfinite(float(value)) for value in terminal])
    terminal_log = np.array(
        [
            np.log1p(float(value)) if ok else np.nan
            for value, ok in zip(terminal, known, strict=True)
        ]
    )
    usable_terminal = died & known[None, :]
    fwd = fwd.where(end_alive | usable_terminal) + np.where(
        ~end_alive & usable_terminal, terminal_log[None, :], 0
    )
    stacked = cast(pd.Series, fwd.stack(future_stack=True))  # noqa: PD013
    traded = cast(pd.Series, wide.notna().stack(future_stack=True))  # noqa: PD013
    return stacked[traded].rename("fwd_ret").to_frame().rename_axis(["date", "symbol"])


def holding_returns(
    prices: pd.DataFrame,
    dates: pd.DatetimeIndex,
    delisting_return: float | None = None,
    delisting_returns: dict[str, float] | None = None,
) -> pd.Series:
    """Simple return from each date in ``dates`` to the next one, per (date, symbol).

    What a portfolio rebalanced on ``dates`` earns. Same rules as
    :func:`compute_forward_returns`: a halt carries the last price; a stock that
    delists before the next date earns its last traded price plus
    ``delisting_return`` (NaN without one). The last date has no next, so no row.
    """
    px = prices[["date", "symbol", "adj_close"]].drop_duplicates(["date", "symbol"], keep="last")
    wide = px.pivot(index="date", columns="symbol", values="adj_close").sort_index()  # noqa: PD010
    filled = wide.ffill()
    dates = pd.DatetimeIndex(sorted(set(dates) & set(wide.index)))
    if len(dates) < 2:
        return pd.Series(dtype=float, name="ret")
    last = np.asarray(wide.notna().iloc[::-1].idxmax(), dtype="datetime64[ns]")
    ends = np.asarray(dates[1:], dtype="datetime64[ns]")
    start = filled.loc[dates[:-1]].to_numpy()
    end = filled.loc[dates[1:]].to_numpy()
    log_ret = np.log(end / start)
    alive = ends[:, None] <= last[None, :]
    cal_end = np.asarray(wide.index, dtype="datetime64[ns]")[-1]
    died = (last < cal_end - np.timedelta64(STALE_DAYS, "D"))[None, :]
    terminal = np.array(
        [(delisting_returns or {}).get(str(symbol), delisting_return) for symbol in wide.columns],
        dtype=object,
    )
    known = np.array([value is not None and np.isfinite(float(value)) for value in terminal])
    terminal_log = np.array(
        [
            np.log1p(float(value)) if ok else np.nan
            for value, ok in zip(terminal, known, strict=True)
        ]
    )
    log_ret = np.where(
        alive,
        log_ret,
        np.where(died & known[None, :], log_ret + terminal_log[None, :], np.nan),
    )
    out = pd.DataFrame(np.expm1(log_ret), index=dates[:-1], columns=wide.columns)
    stacked = cast(pd.Series, out.stack(future_stack=True))  # noqa: PD013
    return stacked.dropna().rename("ret").rename_axis(["date", "symbol"])


def compute_labels(s: Settings, prices: pd.DataFrame) -> pd.Series:
    """Cross-sectionally demeaned, winsorised forward returns.

    Order: winsorize first (clip raw outliers), then demean per date so the
    final label has zero cross-sectional mean by construction.
    """
    from ..data.asx.delistings import terminal_returns

    known_terminal_returns, _ = terminal_returns(prices, s)
    fwd = compute_forward_returns(
        prices,
        s.label.forward_horizon_days,
        s.label.delisting_return,
        known_terminal_returns,
    )["fwd_ret"]
    lo, hi = s.label.winsorize_pct
    qlo = fwd.groupby(level="date").transform(lambda x: x.quantile(lo))
    qhi = fwd.groupby(level="date").transform(lambda x: x.quantile(hi))
    fwd = fwd.clip(lower=qlo, upper=qhi)
    if s.label.cross_sectional_demean:
        means = fwd.groupby(level="date").transform("mean")
        fwd = fwd - means
    return fwd.rename("label")
