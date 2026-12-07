"""ASX fundamentals: report dates, half-year derivation, repo-schema datasets.

Two things matter for look-ahead:

1. **Availability.** A fixed rule would assume a number is public ``period_end + 90``
   days. Here every row carries the date it was actually reported, and the
   factor pipeline lets a value in on that date (plus a day's buffer). The
   fixed lag survives only as the fallback for rows with no report date.
2. **Cadence.** ASX companies report half-yearly (Appendix 4D for the first
   half, 4E for the full year). The full-year statement covers twelve months
   and the first-half statement six, so the *second half* is the full year
   minus the first half. :func:`derive_half_years` does that subtraction so
   trailing-twelve-month sums add two clean half-years instead of double
   counting.

Input is the "wide" table described in :mod:`csfm.data.asx.schema`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ...config import Settings
from ...logging_setup import get_logger
from ..store import write_parquet_partitioned
from .schema import (
    ALL_ITEMS,
    BALANCE_ITEMS,
    CASHFLOW_ITEMS,
    EARNINGS_ITEMS,
    FLOW_ITEMS,
    FREQUENCY_BY_MONTHS,
    INCOME_ITEMS,
    WIDE_KEYS,
    normalise_symbol,
)

log = get_logger(__name__)

VALID_PERIOD_MONTHS = (3, 6, 12)
# H1 for a full-year row ends six months earlier; vendors differ by a few days
# (30 June -> 31 December), so match within this many days.
H1_MATCH_TOLERANCE_DAYS = 25
DATASETS = ("income", "balance", "cashflow", "earnings", "shares")


def availability_date(
    period_end: pd.Series,
    report_date: pd.Series | None,
    s: Settings,
) -> pd.Series:
    """First date a statement row may be used.

    With ``factors.use_report_dates`` a row is visible from its report date plus
    ``report_date_buffer_days``. Rows with no report date, or one *before* the
    period end (a vendor bug), fall back to ``period_end + lag``. Without the
    switch every row uses the fixed lag.
    """
    pe = pd.to_datetime(period_end)
    lagged = pe + pd.Timedelta(days=s.factors.fundamental_publication_lag_days)
    if not s.factors.use_report_dates or report_date is None:
        return lagged
    rd = pd.to_datetime(report_date)
    valid = rd.notna() & (rd > pe)  # no one reports on the balance date: that's a placeholder
    reported = rd + pd.Timedelta(days=s.factors.report_date_buffer_days)
    return reported.where(valid, lagged)


def validate_wide(wide: pd.DataFrame, s: Settings) -> tuple[pd.DataFrame, dict[str, int]]:
    """Coerce types, drop unusable rows, and keep the first-reported value.

    Returns the cleaned frame and a dict of what was dropped, so the caller can
    log it. Nothing here raises on messy vendor data except missing key columns.
    """
    missing = [c for c in WIDE_KEYS if c not in wide.columns]
    if missing:
        raise ValueError(f"fundamentals table is missing required columns: {missing}")

    stats = {
        "rows_in": len(wide),
        "bad_rows": 0,
        "non_target_currency": 0,
        "report_before_period_end": 0,
        "restatements_removed": 0,
    }
    clean = wide.copy()
    clean["symbol"] = clean["symbol"].map(normalise_symbol)
    clean["period_end"] = pd.to_datetime(clean["period_end"], errors="coerce").dt.normalize()
    clean["report_date"] = pd.to_datetime(clean["report_date"], errors="coerce").dt.normalize()
    clean["period_months"] = pd.to_numeric(clean["period_months"], errors="coerce")
    ok = clean["period_end"].notna() & clean["period_months"].isin(VALID_PERIOD_MONTHS)
    stats["bad_rows"] = int((~ok).sum())
    clean = clean[ok].copy()
    clean["period_months"] = clean["period_months"].astype(int)

    for col in ALL_ITEMS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce") if col in clean.columns else np.nan

    target = s.factors.statement_currency.upper()
    foreign = pd.Series(False, index=clean.index)
    if "currency" in clean.columns:
        cur = clean["currency"].astype("string").str.upper()
        foreign = ~(cur.isna() | (cur == target)).fillna(False).astype(bool)
        stats["non_target_currency"] = int(foreign.sum())
        # A share count is the same in any currency: BHP, CSL, RIO report in USD but still
        # need one for market cap. Only the money items are dropped (no FX history here).
        money = [c for c in ALL_ITEMS if c != "shares_outstanding"]
        clean.loc[foreign, money] = np.nan
        keep = ~foreign | clean["shares_outstanding"].notna()
        clean, foreign = clean[keep].copy(), foreign[keep]
    clean["currency"] = target
    clean["_foreign"] = foreign.to_numpy()

    early = clean["report_date"].notna() & (clean["report_date"] <= clean["period_end"])
    stats["report_before_period_end"] = int(early.sum())
    clean.loc[early, "report_date"] = pd.NaT

    # A restated figure was not known on the original date. Keep what was
    # reported first; vendors that only store the latest restatement under the
    # original date can't be corrected here (see docs/asx_universe.md).
    # an AUD row beats a shares-only foreign row for the same period
    clean = clean.sort_values(
        ["symbol", "period_end", "period_months", "_foreign", "report_date"], na_position="last"
    )
    before = len(clean)
    clean = clean.drop_duplicates(["symbol", "period_end", "period_months"], keep="first")
    stats["restatements_removed"] = before - len(clean)
    return clean.drop(columns="_foreign").reset_index(drop=True), stats


def derive_half_years(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add the second half of each fiscal year as ``full year - first half``.

    The derived row has ``period_months == 6``, the full-year row's report date
    and balance sheet, and ``derived == True``. A full-year row with no matching
    first half still yields a row (its balance sheet is valid) with the flows
    left empty, since the second half can't be known. A vendor that already
    supplies a discrete second half is respected: nothing is derived for it.
    """
    stats = {"h2_derived": 0, "h2_missing_h1": 0, "h2_already_present": 0}
    out = df.copy()
    out["derived"] = False
    fy = out[out["period_months"] == 12]
    if fy.empty:
        return out, stats

    h1 = out[out["period_months"] == 6]
    present = set(zip(h1["symbol"], h1["period_end"], strict=False))
    need = fy[
        [(sym, pe) not in present for sym, pe in zip(fy["symbol"], fy["period_end"], strict=False)]
    ]
    stats["h2_already_present"] = len(fy) - len(need)
    if need.empty:
        return out, stats

    flows = [c for c in FLOW_ITEMS if c in out.columns]
    need = need.assign(h1_end=need["period_end"] - pd.DateOffset(months=6)).sort_values("h1_end")
    first_half = (
        h1[["symbol", "period_end", *flows]]
        .rename(columns={"period_end": "h1_period_end", **{c: f"{c}__h1" for c in flows}})
        .sort_values("h1_period_end")
    )
    merged = pd.merge_asof(
        need,
        first_half,
        left_on="h1_end",
        right_on="h1_period_end",
        by="symbol",
        tolerance=pd.Timedelta(days=H1_MATCH_TOLERANCE_DAYS),
        direction="nearest",
    )
    matched = merged["h1_period_end"].notna()
    for c in flows:
        merged[c] = (merged[c] - merged[f"{c}__h1"]).where(matched)
    stats["h2_derived"] = int(matched.sum())
    stats["h2_missing_h1"] = int((~matched).sum())

    derived = merged.drop(columns=["h1_end", "h1_period_end", *[f"{c}__h1" for c in flows]])
    derived["period_months"] = 6
    derived["derived"] = True
    both = pd.concat([out, derived[out.columns]], ignore_index=True)
    return both.sort_values(["symbol", "period_end", "period_months"]).reset_index(drop=True), stats


def to_repo_datasets(disc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split the wide table into the datasets ``factors/fundamental.py`` reads.

    Column names are the ones ``factors/fundamental.py`` reads (``fiscalDateEnding``,
    ``frequency``, ``reportedDate`` ...) so the same loader works for both
    markets. ``shares`` is new: shares outstanding stamped with the date they
    became public, which is what market capitalisation is built from.
    """
    d = disc.copy()
    d["fiscalDateEnding"] = d["period_end"]
    d["reportedDate"] = d["report_date"]
    d["frequency"] = d["period_months"].map(FREQUENCY_BY_MONTHS)
    base = ["symbol", "fiscalDateEnding", "reportedDate", "frequency"]
    out: dict[str, pd.DataFrame] = {}
    for name, items in (
        ("income", INCOME_ITEMS),
        ("balance", BALANCE_ITEMS),
        ("cashflow", CASHFLOW_ITEMS),
        ("earnings", EARNINGS_ITEMS),
    ):
        frame = d[[*base, *[c for c in items if c in d.columns]]].copy()
        frame["statement"] = name
        out[name] = frame
    out["shares"] = d.loc[d["shares_outstanding"].notna(), [*base, "shares_outstanding"]].copy()
    return out


def normalise_fundamentals(
    wide: pd.DataFrame, s: Settings
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Validate -> derive second halves -> split into repo datasets."""
    clean, stats = validate_wide(wide, s)
    disc, derive_stats = derive_half_years(clean)
    stats.update(derive_stats)
    log.info("ASX fundamentals normalised: %s", stats)
    return to_repo_datasets(disc), stats


def replace_symbol_partitions(df: pd.DataFrame, base: Path, partition_cols: list[str]) -> int:
    """Write ``df`` under ``base``, replacing any existing partitions for its symbols.

    ``write_parquet_partitioned`` replaces only the partitions it writes, so a
    symbol's old partitions that the new data no longer covers (a year, say) would
    survive. Clearing each symbol's folder first makes ingest idempotent without
    touching symbols that aren't in this run.
    """
    if df.empty:
        return 0
    for sym in df["symbol"].astype(str).unique():
        folder = base / f"symbol={sym}"
        if folder.exists():
            shutil.rmtree(folder)
    return write_parquet_partitioned(df, base, partition_cols)


def write_fundamentals(s: Settings, datasets: dict[str, pd.DataFrame]) -> None:
    out_dir = Path(s.data.fundamentals_dir)
    for name in DATASETS:
        frame = datasets.get(name)
        if frame is None or frame.empty:
            continue
        replace_symbol_partitions(frame, out_dir / name, ["symbol"])
        log.info("Wrote fundamentals/%s: %d rows", name, len(frame))


def cadence_summary(wide: pd.DataFrame) -> pd.Series:
    """Rows per ``period_months`` value, to see what a vendor actually delivers."""
    return wide["period_months"].value_counts().sort_index()
