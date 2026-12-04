"""Vendor-neutral CSV importers.

Norgate, SIRCA and Morningstar DatAnalysis all export files rather than serve
an API. Rather than guess each vendor's column names (none of them are
verified here), the importers accept any CSV plus a ``column_map`` from the
vendor's header to the canonical one, e.g. ``{"Unadjusted Close": "close",
"Close": "adj_close"}``. If a price file has no ``symbol`` column, the file name
(``BHP.csv``) is used, which is how per-symbol exports usually arrive.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ...logging_setup import get_logger
from .schema import MASTER_COLUMNS, WIDE_COLUMNS, coerce_prices, empty_prices, normalise_symbol

log = get_logger(__name__)


def _csv_paths(path: str | Path) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        return sorted(p.glob("*.csv"))
    return [p]


def _renamed(frame: pd.DataFrame, column_map: dict[str, str] | None) -> pd.DataFrame:
    if column_map:
        frame = frame.rename(columns=column_map)
    frame.columns = pd.Index([str(c).strip() for c in frame.columns])
    return frame


def _require_unique_columns(df: pd.DataFrame, source: object) -> None:
    """A header map that sends two vendor columns to one name would silently pick one."""
    dup = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
    if dup:
        raise ValueError(
            f"{source}: more than one column ends up named {dup}. Give each vendor column its "
            "own canonical name with --map (for example 'Unadjusted Close=close' and "
            "'Close=adj_close')."
        )


def load_prices_csv(path: str | Path, column_map: dict[str, str] | None = None) -> pd.DataFrame:
    """One CSV, or a folder of per-symbol CSVs -> canonical prices."""
    frames = []
    for csv in _csv_paths(path):
        frame = _renamed(pd.read_csv(csv), column_map)
        frame.columns = pd.Index([c.lower().replace(" ", "_") for c in frame.columns])
        _require_unique_columns(frame, csv.name)
        if "symbol" not in frame.columns:
            frame["symbol"] = normalise_symbol(csv.stem)
        frames.append(frame)
    if not frames:
        return empty_prices()
    return coerce_prices(pd.concat(frames, ignore_index=True))


def load_master_csv(path: str | Path, column_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Security master CSV -> ``MASTER_COLUMNS``. Unknown columns are dropped."""
    frame = _renamed(pd.read_csv(path), column_map)
    frame.columns = pd.Index([c.lower().replace(" ", "_") for c in frame.columns])
    _require_unique_columns(frame, Path(path).name)
    if "symbol" not in frame.columns:
        raise ValueError("security master needs a 'symbol' column")
    frame["symbol"] = frame["symbol"].map(normalise_symbol)
    for col in ("listing_date", "delisting_date"):
        frame[col] = pd.to_datetime(frame[col], errors="coerce") if col in frame.columns else pd.NaT
    for col in MASTER_COLUMNS:
        if col not in frame.columns:
            frame[col] = None
    if "sector" in frame.columns:
        frame["sector"] = frame["sector"].fillna("Unknown")
    return frame[MASTER_COLUMNS].drop_duplicates("symbol", keep="last").reset_index(drop=True)


def load_fundamentals_csv(
    path: str | Path, column_map: dict[str, str] | None = None
) -> pd.DataFrame:
    """Wide fundamentals CSV (see ``schema.py``) -> frame ready for ``normalise_fundamentals``."""
    frames = []
    for p in _csv_paths(path):
        frame = _renamed(pd.read_csv(p), column_map)
        _require_unique_columns(frame, p.name)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=WIDE_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def parse_column_map(pairs: list[str] | None) -> dict[str, str]:
    """``["Unadjusted Close=close", "Close=adj_close"]`` -> dict (for CLI ``--map`` flags)."""
    out: dict[str, str] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--map expects 'Vendor Header=canonical', got {pair!r}")
        src, dst = pair.split("=", 1)
        out[src.strip()] = dst.strip()
    return out
