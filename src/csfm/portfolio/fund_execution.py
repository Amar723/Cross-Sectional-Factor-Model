"""Actual-volume, multi-session execution for the ASX fund."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from ..config import FundCfg


@dataclass
class ExecutionResult:
    actual_delta: pd.Series
    orders: pd.DataFrame
    fills: pd.DataFrame
    cost_parts: dict[str, float]


def _cell(frame: pd.DataFrame, date: pd.Timestamp, symbol: str) -> float:
    return float(cast(Any, frame.loc[date, symbol])) if symbol in frame.columns else np.nan


def execute_weight_orders(
    requested_delta: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    daily_price: pd.DataFrame,
    daily_value: pd.DataFrame,
    half_spread_bps: pd.Series,
    volatility: pd.Series,
    f: FundCfg,
) -> ExecutionResult:
    """Fill desired weight changes over at most ``liquidity_days`` real sessions.

    A fill cannot exceed ``liquidity_participation`` of that session's actual
    dollar value traded. Missing prices or zero volume consume an attempt but
    cannot fill the order.
    """
    requested = requested_delta[requested_delta.abs() > 1e-12].astype(float)
    sessions = daily_price.index[(daily_price.index >= start) & (daily_price.index < end)]
    sessions = pd.DatetimeIndex(sessions[: f.liquidity_days])
    actual = pd.Series(0.0, index=requested.index, dtype=float)
    orders: list[dict] = []
    fills: list[dict] = []
    cost = brokerage = spread_cost = impact_cost = 0.0

    for sym, requested_weight in requested.items():
        symbol = cast(str, sym)
        remaining = float(requested_weight)
        attempted = 0
        for date in sessions:
            attempted += 1
            price = _cell(daily_price, date, symbol)
            value = _cell(daily_value, date, symbol)
            if not np.isfinite(price) or price <= 0 or not np.isfinite(value) or value <= 0:
                continue
            capacity_weight = f.liquidity_participation * float(value) / f.nav
            fill_weight = float(np.sign(remaining) * min(abs(remaining), capacity_weight))
            if abs(fill_weight) <= 1e-12:
                continue
            participation = min(1.0, abs(fill_weight) * f.nav / float(value))
            spread_bps = max(
                f.min_half_spread_bps,
                float(half_spread_bps.get(symbol, f.min_half_spread_bps)),
            )
            vol = float(volatility.get(symbol, 0.05))
            vol = vol if np.isfinite(vol) and vol >= 0 else 0.05
            brokerage_rate = f.brokerage_bps / 1e4
            spread_rate = spread_bps / 1e4
            impact_rate = f.impact_vol_mult * vol * np.sqrt(participation)
            scale = f.cost_multiplier * abs(fill_weight)
            fill_brokerage = scale * brokerage_rate
            fill_spread = scale * spread_rate
            fill_impact = scale * impact_rate
            fill_cost = fill_brokerage + fill_spread + fill_impact
            brokerage += fill_brokerage
            spread_cost += fill_spread
            impact_cost += fill_impact
            cost += fill_cost
            actual[symbol] += fill_weight
            remaining -= fill_weight
            fills.append(
                {
                    "date": pd.Timestamp(date),
                    "symbol": str(symbol),
                    "side": "buy" if fill_weight > 0 else "sell",
                    "fill_weight": fill_weight,
                    "fill_notional": abs(fill_weight) * f.nav,
                    "price": float(price),
                    "session_value_traded": float(value),
                    "participation": participation,
                    "cost": fill_cost,
                    "cost_brokerage": fill_brokerage,
                    "cost_spread": fill_spread,
                    "cost_impact": fill_impact,
                }
            )
            if abs(remaining) <= 1e-12:
                remaining = 0.0
                break
        filled_weight = float(actual[symbol])
        orders.append(
            {
                "created_date": pd.Timestamp(start),
                "symbol": str(symbol),
                "side": "buy" if requested_weight > 0 else "sell",
                "requested_weight": float(requested_weight),
                "requested_notional": abs(float(requested_weight)) * f.nav,
                "filled_weight": filled_weight,
                "filled_notional": abs(filled_weight) * f.nav,
                "unfilled_weight": remaining,
                "unfilled_notional": abs(remaining) * f.nav,
                "sessions_attempted": attempted,
                "status": "filled" if remaining == 0.0 else "expired",
            }
        )

    return ExecutionResult(
        actual_delta=actual,
        orders=pd.DataFrame(orders),
        fills=pd.DataFrame(fills),
        cost_parts={
            "cost": cost,
            "cost_brokerage": brokerage,
            "cost_spread": spread_cost,
            "cost_impact": impact_cost,
        },
    )
