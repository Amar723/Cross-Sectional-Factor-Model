"""ASX delisting outcomes, identity checks, and terminal-return sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...config import Settings

OUTCOME_TYPES = {"cash", "stock", "mixed", "worthless", "unknown"}


@dataclass(frozen=True)
class DelistingEvent:
    symbol: str
    company_name: str
    effective_date: pd.Timestamp
    settlement_date: pd.Timestamp
    reason: str
    outcome_type: str
    cash_per_share: float = 0.0
    acquirer_symbol: str | None = None
    exchange_ratio: float = 0.0
    source_url: str | None = None
    notes: str | None = None
    identified_outcome: bool = False


def _catalog_path(s: Settings) -> Path:
    path = Path(s.delistings.outcomes_path)
    return path if path.is_absolute() else Path(s.project_root) / path


def load_outcome_catalog(s: Settings) -> pd.DataFrame:
    """Load source-linked outcomes. Known rows must identify the actual company."""
    path = _catalog_path(s)
    if not path.exists():
        return pd.DataFrame()
    out = pd.read_csv(path)
    required = {
        "symbol",
        "company_name",
        "effective_date",
        "reason",
        "outcome_type",
        "source_url",
    }
    missing = required.difference(out.columns)
    if missing:
        raise ValueError(f"ASX delisting catalog is missing columns: {sorted(missing)}")
    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
    out["company_name"] = out["company_name"].astype(str).str.strip()
    out["effective_date"] = pd.to_datetime(out["effective_date"], errors="raise")
    out["outcome_type"] = out["outcome_type"].astype(str).str.lower()
    invalid = sorted(set(out["outcome_type"]).difference(OUTCOME_TYPES))
    if invalid:
        raise ValueError(f"Unknown ASX delisting outcome types: {invalid}")
    for column in ("cash_per_share", "exchange_ratio"):
        if column not in out:
            out[column] = 0.0
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)
        if (out[column] < 0).any():
            raise ValueError(f"{column} cannot be negative")
    if out["symbol"].duplicated().any():
        dup = sorted(out.loc[out["symbol"].duplicated(), "symbol"].unique())
        raise ValueError(f"Duplicate ASX delisting outcomes: {dup}")
    known = out["outcome_type"] != "unknown"
    missing_source = out["source_url"].isna() | out["source_url"].astype(str).str.strip().eq("")
    if (known & missing_source).any():
        syms = sorted(out.loc[known & missing_source, "symbol"].unique())
        raise ValueError(f"Known ASX delisting outcomes require source_url: {syms}")
    return out


def _norm_name(value: Any) -> str:
    return " ".join(str(value).casefold().replace("limited", "ltd").split())


def _next_session(date: pd.Timestamp, calendar: pd.DatetimeIndex) -> pd.Timestamp | None:
    position = int(calendar.searchsorted(pd.Timestamp(date), side="left"))
    return calendar[position] if position < len(calendar) else None


def build_delisting_events(
    prices: pd.DataFrame,
    s: Settings,
    security_master: pd.DataFrame | None = None,
) -> list[DelistingEvent]:
    """Match known outcomes by code and identity, then add unresolved terminal histories."""
    if not s.delistings.enabled or prices.empty:
        return []
    px = prices[["date", "symbol"]].copy()
    px["date"] = pd.to_datetime(px["date"])
    px["symbol"] = px["symbol"].astype(str)
    calendar = pd.DatetimeIndex(px["date"].unique()).sort_values()
    first = px.groupby("symbol")["date"].min()
    last = px.groupby("symbol")["date"].max()
    data_end = calendar.max()

    if security_master is None:
        try:
            from .universe import load_security_master

            security_master = load_security_master(s)
        except (FileNotFoundError, RuntimeError):
            security_master = pd.DataFrame()
    master = (
        security_master.drop_duplicates("symbol").set_index("symbol")
        if security_master is not None and not security_master.empty
        else pd.DataFrame()
    )
    catalog = load_outcome_catalog(s)
    events: dict[str, DelistingEvent] = {}
    tolerance = pd.Timedelta(days=int(s.delistings.stale_calendar_days))

    for row in catalog.to_dict("records"):
        symbol = str(row["symbol"])
        if symbol not in last.index or symbol not in master.index:
            continue
        master_row = master.loc[symbol]
        if _norm_name(master_row.get("name")) != _norm_name(row["company_name"]):
            continue
        catalog_isin = row.get("isin")
        master_isin = master_row.get("isin")
        if (
            pd.notna(catalog_isin)
            and str(catalog_isin).strip()
            and (pd.isna(master_isin) or str(master_isin).strip() != str(catalog_isin).strip())
        ):
            continue
        effective = pd.Timestamp(row["effective_date"])
        if (
            effective < pd.Timestamp(first[symbol])
            or effective > pd.Timestamp(last[symbol]) + tolerance
        ):
            continue
        settlement = _next_session(effective, calendar)
        if settlement is None:
            continue
        acquirer = row.get("acquirer_symbol")
        events[symbol] = DelistingEvent(
            symbol=symbol,
            company_name=str(row["company_name"]),
            effective_date=effective,
            settlement_date=settlement,
            reason=str(row["reason"]),
            outcome_type=str(row["outcome_type"]),
            cash_per_share=float(row.get("cash_per_share", 0.0)),
            acquirer_symbol=(
                None if pd.isna(acquirer) or not str(acquirer).strip() else str(acquirer).strip()
            ),
            exchange_ratio=float(row.get("exchange_ratio", 0.0)),
            source_url=str(row["source_url"]),
            notes=None if pd.isna(row.get("notes")) else str(row.get("notes")),
            identified_outcome=str(row["outcome_type"]) != "unknown",
        )

    stale_cutoff = data_end - tolerance
    for sym, last_date in last.items():
        symbol = str(sym)
        if symbol == s.universe.benchmark_symbol or symbol in events or last_date > stale_cutoff:
            continue
        settlement = _next_session(pd.Timestamp(last_date) + pd.Timedelta(days=1), calendar)
        if settlement is None:
            continue
        company = (
            str(master.loc[symbol].get("name", "Unknown")) if symbol in master.index else "Unknown"
        )
        events[symbol] = DelistingEvent(
            symbol=symbol,
            company_name=company,
            effective_date=pd.Timestamp(last_date),
            settlement_date=settlement,
            reason="unknown_terminal_price_history",
            outcome_type="unknown",
            notes="No source-linked shareholder outcome was available",
        )
    return sorted(events.values(), key=lambda event: (event.settlement_date, event.symbol))


def terminal_returns(
    prices: pd.DataFrame,
    s: Settings,
    security_master: pd.DataFrame | None = None,
    unknown_return: float | None = None,
) -> tuple[dict[str, float], list[DelistingEvent]]:
    """Return each terminal payment as a return from the target's last traded price."""
    events = build_delisting_events(prices, s, security_master)
    px = prices[["date", "symbol", "adj_close"]].copy()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"])
    last_price = px.groupby("symbol")["adj_close"].last()
    values: dict[str, float] = {}
    for event in events:
        reference = float(last_price.get(event.symbol, np.nan))
        settlement: float | None = None
        if event.outcome_type in {"cash", "worthless"}:
            settlement = event.cash_per_share
        elif event.outcome_type in {"stock", "mixed"} and event.acquirer_symbol:
            buyer = px[
                (px["symbol"] == event.acquirer_symbol) & (px["date"] >= event.effective_date)
            ]
            if not buyer.empty:
                settlement = event.cash_per_share + event.exchange_ratio * float(
                    buyer.iloc[0]["adj_close"]
                )
        if not np.isfinite(reference) or reference <= 0:
            continue
        if settlement is not None and np.isfinite(settlement):
            values[event.symbol] = settlement / reference - 1.0
        else:
            fallback = s.delistings.unknown_return if unknown_return is None else unknown_return
            if fallback is not None:
                values[event.symbol] = float(fallback)
    return values, events


def sensitivity_frame(events: list[DelistingEvent], returns: list[float]) -> pd.DataFrame:
    rows = []
    for event in events:
        if event.identified_outcome:
            continue
        for assumed_return in returns:
            rows.append(
                {
                    "symbol": event.symbol,
                    "company_name": event.company_name,
                    "settlement_date": event.settlement_date,
                    "assumed_return": float(assumed_return),
                }
            )
    return pd.DataFrame(rows)
