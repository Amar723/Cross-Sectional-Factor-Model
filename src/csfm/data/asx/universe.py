"""Point-in-time "outside the ASX 100" universe (QSM-3).

At every rebalance date ``t`` the investable set is rebuilt from information
available at ``t`` and nothing later: prices and volumes up to ``t``, and
shares outstanding / revenue only from reports published on or before ``t``.
Delisted names stay in the history until they stop trading, so the cross
section a model sees in 2014 includes the companies that later failed.

Rules, applied in this order (the first one a name fails is its ``reason``):

1. ``no_mcap``      no market cap (no share count yet) or no price for 20 days
2. ``asx100``       ranks inside the top ``exclude_top_n_by_mcap`` by market cap
                    (stand-in for the index; see ``index_rank_buffer`` hysteresis)
3. ``new_listing``  fewer than ``min_listing_days`` trading days of history, so
                    liquidity can't be measured yet (checked before the liquidity rules).
                    After a gap of ``RELIST_GAP_DAYS`` the count restarts and needs
                    ``RELIST_MIN_DAYS``: the code was reused or the company spent
                    months suspended, so the old prices say nothing about the new ones
4. ``min_mcap``     market cap below ``position_size / max_position_pct_of_mcap``
5. ``min_price``    below ``min_price`` (tick size makes spreads huge under ~50c)
6. ``min_adv``      median daily value traded below
                    ``position_size / (max_participation * max_days_to_build)``
7. ``stale``        no trade for more than ``max_days_since_trade`` days (suspended)
8. ``sparse``       traded on fewer than ``min_traded_days_frac`` of recent days
9. ``pre_revenue``  resources / biotech with trailing revenue under the threshold
                    (only when ``exclude_pre_revenue_resources_biotech`` is on)

Convention: information "at t" means the close of day ``t``, matching how the
features and labels are built elsewhere in the repo.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ...config import PitUniverseCfg, Settings
from ...logging_setup import get_logger
from ..store import read_parquet_dataset, write_parquet_partitioned
from .fundamentals import availability_date
from .schema import PERIODS_PER_YEAR

log = get_logger(__name__)

RANKABLE_MAX_STALE_DAYS = 20  # a name with no price for a month drops out of the ranking
NEVER = 10**6  # "has not happened yet" sentinel; a constant so it can't encode the data length
RELIST_GAP_DAYS = 180  # calendar days without a price = a new series; matches the audit's check
RELIST_MIN_DAYS = 252  # a year of fresh history, so 12-month price features never span the gap
REASONS = [
    "no_mcap",
    "asx100",
    "new_listing",
    "min_mcap",
    "min_price",
    "min_adv",
    "stale",
    "sparse",
    "pre_revenue",
    "no_trades",  # large-cap mode (include_top_n_by_adv) only
    "outside_top_n",  # large-cap mode only
]
ELIGIBILITY_DIR = "universe_pit"


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


def rebalance_dates(calendar: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Calendar days on ``freq`` snapped forward to the next trading day."""
    cal = pd.DatetimeIndex(np.sort(calendar.unique()))
    if len(cal) == 0:
        return cal
    rebal = pd.date_range(cal.min(), cal.max(), freq=freq)
    idx = cal.searchsorted(rebal, side="left")
    return cal[idx[idx < len(cal)]].unique()


def _ns(series: pd.Series) -> pd.Series:
    """merge_asof refuses keys with different datetime resolutions."""
    return pd.to_datetime(series).astype("datetime64[ns]")


def share_count_pit(shares: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """``symbol, available_from, shares_outstanding`` from the ``shares`` dataset.

    Each count is the median of the last three published (past data only): EODHD's
    ASX counts often hold a single wrong value that reverts at the next report, and
    the median outvotes it, at the cost of adopting a genuine change one report late.
    """
    if shares.empty:
        return pd.DataFrame(columns=["symbol", "available_from", "shares_outstanding"])
    d = shares.copy()
    d["symbol"] = d["symbol"].astype(str)
    d["available_from"] = availability_date(d["fiscalDateEnding"], d.get("reportedDate"), s)
    d = d.dropna(subset=["available_from", "shares_outstanding"])
    d = d[d["shares_outstanding"] > 0]
    d = d.sort_values(["symbol", "available_from"]).drop_duplicates(
        ["symbol", "available_from"], keep="last"
    )
    # until three counts exist, the latest count (a median of two would be an invented average)
    med = d.groupby("symbol")["shares_outstanding"].transform(lambda x: x.rolling(3).median())
    d["shares_outstanding"] = med.fillna(d["shares_outstanding"])
    return d[["symbol", "available_from", "shares_outstanding"]].reset_index(drop=True)


def pit_market_cap(prices: pd.DataFrame, shares: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Daily market cap = raw close x the latest share count *published by that day*.

    Returns ``date, symbol, mcap``. Rows with no published share count yet have
    ``mcap = NaN``. Using a single latest-overview snapshot here is exactly the
    look-ahead QSM-18 describes; this series avoids it.
    """
    px = prices[["date", "symbol", "close"]].copy()
    px["symbol"] = px["symbol"].astype(str)
    px["date"] = _ns(px["date"])
    sh = share_count_pit(shares, s)
    if sh.empty:
        px["mcap"] = np.nan
        return px[["date", "symbol", "mcap"]]
    sh["available_from"] = _ns(sh["available_from"])
    out = pd.merge_asof(
        px.sort_values("date"),
        sh.sort_values("available_from"),
        left_on="date",
        right_on="available_from",
        by="symbol",
        direction="backward",
    )
    out["mcap"] = out["close"] * out["shares_outstanding"]
    return out[["date", "symbol", "mcap"]].sort_values(["symbol", "date"]).reset_index(drop=True)


def revenue_ttm_pit(income: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Trailing-twelve-month revenue with the date each value became public.

    Sums the last ``periods_per_year`` statements of the configured cadence and
    needs all of them, so one missing half-year gives ``NaN`` rather than half
    a year of revenue.
    """
    cols = ["symbol", "available_from", "revenue_ttm"]
    if income.empty or "totalRevenue" not in income.columns:
        return pd.DataFrame(columns=cols)
    freq = s.factors.statement_frequency
    ppy = PERIODS_PER_YEAR[freq]
    d = income[income["frequency"] == freq].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    d["symbol"] = d["symbol"].astype(str)
    d = d.sort_values(["symbol", "fiscalDateEnding"]).drop_duplicates(
        ["symbol", "fiscalDateEnding"], keep="last"
    )
    d["revenue_ttm"] = d.groupby("symbol")["totalRevenue"].transform(
        lambda x: x.rolling(ppy, min_periods=ppy).sum()
    )
    d["available_from"] = availability_date(d["fiscalDateEnding"], d.get("reportedDate"), s)
    d = d.dropna(subset=["available_from"])
    return d[cols].sort_values("available_from").reset_index(drop=True)


def segment_flags(master: pd.DataFrame, pit: PitUniverseCfg) -> pd.DataFrame:
    """``is_resource`` / ``is_biotech`` per symbol from sector and industry text."""
    sector = master["sector"].fillna("").astype(str).str.lower().str.strip()
    text = sector.str.cat(master["industry"].fillna("").astype(str).str.lower(), sep=" ")

    def has(keywords: list[str]) -> pd.Series:
        pattern = "|".join(k.lower() for k in keywords)
        return (
            text.str.contains(pattern, regex=True)
            if pattern
            else pd.Series(False, index=text.index)
        )

    return pd.DataFrame(
        {
            "symbol": master["symbol"].astype(str).to_numpy(),
            "is_resource": (
                sector.isin(pit.resource_sectors) | has(pit.resource_keywords)
            ).to_numpy(),
            "is_biotech": (sector.isin(pit.biotech_sectors) | has(pit.biotech_keywords)).to_numpy(),
        }
    )


def _excluded_types(master: pd.DataFrame, pit: PitUniverseCfg) -> pd.Series:
    kinds = master["security_type"].fillna("").astype(str).str.lower()
    pattern = "|".join(pit.exclude_security_types)
    if not pattern:
        return pd.Series(False, index=master.index)
    return kinds.str.contains(pattern, regex=True)


# ---------------------------------------------------------------------------
# the point-in-time computation
# ---------------------------------------------------------------------------


def compute_pit_eligibility(
    prices: pd.DataFrame,
    shares: pd.DataFrame,
    master: pd.DataFrame,
    income: pd.DataFrame,
    rebal: pd.DatetimeIndex,
    s: Settings,
) -> pd.DataFrame:
    """Eligibility of every listed name at every rebalance date.

    Returns one row per ``(date, symbol)`` for names with a price in the last 20
    days, with the size / liquidity measures, the segment flags, an ``eligible``
    boolean and the first rule a name failed (``reason``; empty if eligible).
    """
    pit = s.universe.pit
    master = master.drop_duplicates("symbol", keep="last").copy()
    master["symbol"] = master["symbol"].astype(str)
    master = master[~_excluded_types(master, pit).to_numpy()]

    px = prices.copy()
    px["symbol"] = px["symbol"].astype(str)
    outside = ~px["symbol"].isin(master["symbol"])
    if outside.any():
        log.info(
            "Eligibility: ignoring %d symbols with no master row or an excluded type (e.g. index/ETF)",
            px.loc[outside, "symbol"].nunique(),
        )
    px = px[~outside]
    if px.empty or len(rebal) == 0:
        return pd.DataFrame(columns=["date", "symbol", "eligible", "reason"])

    px["date"] = _ns(px["date"])
    px = px.drop_duplicates(["date", "symbol"], keep="last")
    close = px.pivot(index="date", columns="symbol", values="close").sort_index()  # noqa: PD010
    adj = px.pivot(index="date", columns="symbol", values="adj_close")  # noqa: PD010
    vol = px.pivot(index="date", columns="symbol", values="volume")  # noqa: PD010
    adj, vol = adj.reindex_like(close), vol.reindex_like(close)
    mcap_long = pit_market_cap(px, shares, s)
    # Forward-fill so a name suspended for a few days keeps its last cap and price; the
    # ``since_row`` gate below stops a delisted name from being carried indefinitely.
    mcap = (
        mcap_long.pivot(index="date", columns="symbol", values="mcap")  # noqa: PD010
        .reindex_like(close)
        .ffill()
        .to_numpy()
    )

    syms = close.columns.to_numpy()
    cal = close.index
    n, m = close.shape
    c_arr = close.to_numpy()
    c_last = close.ffill().to_numpy()
    # Liquidity uses adj_close x volume: EODHD's volume is split-adjusted but its raw
    # close is not, so raw x volume mis-states value across splits and share
    # consolidations (common in micro caps). adj_close x volume cancels the split
    # factor and is low only by the cumulative dividend factor (conservative).
    tv = np.nan_to_num(adj.to_numpy() * vol.to_numpy(), nan=0.0)
    traded = np.nan_to_num(vol.to_numpy(), nan=0.0) > 0
    has_row = ~np.isnan(c_arr)

    pos = np.arange(n)[:, None]
    last_trade = np.maximum.accumulate(np.where(traded, pos, -1), axis=0)
    last_row = np.maximum.accumulate(np.where(has_row, pos, -1), axis=0)
    first_row = np.where(has_row.any(axis=0), has_row.argmax(axis=0), NEVER)
    left_truncated = first_row <= 5  # already trading when our data starts
    prev_row = np.vstack([np.full((1, m), -1), last_row[:-1]])
    day = (cal - cal[0]).days.to_numpy()
    gap = day[:, None] - day[np.maximum(prev_row, 0)]
    restart = has_row & (prev_row >= 0) & (gap > RELIST_GAP_DAYS)
    relisted_at = np.maximum.accumulate(np.where(restart, pos, -1), axis=0)

    window = pit.adv_lookback_days
    min_mcap, min_adv = pit.min_mcap, pit.min_adv
    in_index_prev = np.zeros(m, dtype=bool)
    top_n = pit.include_top_n_by_adv
    cut = top_n or pit.exclude_top_n_by_mcap
    labels = REASONS[:8]
    if top_n:  # large-cap mode: mcap_rank holds the value-traded rank, in_asx100_proxy = in top N
        labels = ["no_trades", "outside_top_n", *labels[2:]]
    frames: list[pd.DataFrame] = []

    for t in rebal:
        i = int(cal.searchsorted(t, side="right") - 1)
        if i < 0:
            continue
        lo = max(0, i - window + 1)
        adv = np.median(tv[lo : i + 1], axis=0)
        frac = traded[lo : i + 1].mean(axis=0)
        since_row = np.where(last_row[i] >= 0, i - last_row[i], NEVER)
        since_trade = np.where(last_trade[i] >= 0, i - last_trade[i], NEVER)
        age = np.where(left_truncated, NEVER, i - first_row)
        relisted = relisted_at[i] >= 0
        age = np.where(relisted, i - relisted_at[i], age)
        min_age = np.where(relisted, RELIST_MIN_DAYS, pit.min_listing_days)
        price = c_last[i]
        cap = mcap[i]

        by = adv if top_n else cap
        rankable = np.isfinite(by) & (by > 0) & (since_row <= RANKABLE_MAX_STALE_DAYS)
        rank = np.full(m, np.nan)
        if rankable.any():
            order = pd.Series(by[rankable]).rank(ascending=False, method="first").to_numpy()
            rank[rankable] = order
        in_index = rankable & (
            (rank <= cut) | (in_index_prev & (rank <= cut + pit.index_rank_buffer))
        )
        in_index_prev = in_index

        present = since_row <= RANKABLE_MAX_STALE_DAYS
        fail = [
            ~rankable,
            ~in_index if top_n else in_index,
            age < min_age,
            cap < min_mcap,
            ~(price >= pit.min_price),
            adv < min_adv,
            since_trade > pit.max_days_since_trade,
            frac < pit.min_traded_days_frac,
        ]
        reason = np.select(fail, labels, default="")
        frames.append(
            pd.DataFrame(
                {
                    "date": t,
                    "symbol": syms[present],
                    "mcap": cap[present],
                    "mcap_rank": rank[present],
                    "adv_median": adv[present],
                    "price": price[present],
                    "traded_frac": frac[present],
                    "days_since_trade": since_trade[present],
                    "in_asx100_proxy": in_index[present],
                    "reason": reason[present],
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=["date", "symbol", "eligible", "reason"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = _ns(out["date"])

    flags = segment_flags(master, pit)
    out = out.merge(flags, on="symbol", how="left")
    out = out.merge(master[["symbol", "sector", "industry"]], on="symbol", how="left")
    out[["is_resource", "is_biotech"]] = (
        out[["is_resource", "is_biotech"]].fillna(False).astype(bool)
    )

    rev = revenue_ttm_pit(income, s)
    if rev.empty:
        out["revenue_ttm"] = np.nan
    else:
        rev["available_from"] = _ns(rev["available_from"])
        rev["symbol"] = rev["symbol"].astype(str)
        out = pd.merge_asof(
            out.sort_values("date"),
            rev,
            left_on="date",
            right_on="available_from",
            by="symbol",
            direction="backward",
        ).drop(columns=["available_from"])
    # Missing revenue counts as zero for resources / biotech: an explorer files no sales line.
    out["is_pre_revenue"] = (out["is_resource"] | out["is_biotech"]) & (
        out["revenue_ttm"].fillna(0.0) < pit.pre_revenue_threshold
    )
    if pit.exclude_pre_revenue_resources_biotech:
        newly = (out["reason"] == "") & out["is_pre_revenue"]
        out.loc[newly, "reason"] = "pre_revenue"
    out["eligible"] = out["reason"] == ""
    cols = [
        "date",
        "symbol",
        "eligible",
        "reason",
        "mcap",
        "mcap_rank",
        "adv_median",
        "price",
        "traded_frac",
        "days_since_trade",
        "in_asx100_proxy",
        "sector",
        "industry",
        "is_resource",
        "is_biotech",
        "is_pre_revenue",
        "revenue_ttm",
    ]
    return out[cols].sort_values(["date", "symbol"]).reset_index(drop=True)


def eligibility_counts(elig: pd.DataFrame) -> pd.DataFrame:
    """Per rebalance date: names ranked, proxy-ASX-100 names, eligible, and why others fell out."""
    if elig.empty:
        return pd.DataFrame(columns=["date", "listed", "eligible"])
    g = elig.groupby("date")
    counts = pd.DataFrame(
        {
            "listed": g["symbol"].size(),
            "in_asx100_proxy": g["in_asx100_proxy"].sum(),
            "eligible": g["eligible"].sum(),
            "eligible_resources": elig[elig["eligible"] & elig["is_resource"]]
            .groupby("date")
            .size(),
            "eligible_biotech": elig[elig["eligible"] & elig["is_biotech"]].groupby("date").size(),
            "flagged_pre_revenue": elig[elig["is_pre_revenue"]].groupby("date").size(),
        }
    ).fillna(0)
    by_reason = elig[elig["reason"] != ""].pivot_table(
        index="date", columns="reason", values="symbol", aggfunc="count", fill_value=0
    )
    by_reason = by_reason.add_prefix("out_").reindex(
        columns=[f"out_{r}" for r in REASONS], fill_value=0
    )
    return counts.join(by_reason).fillna(0).astype(int).reset_index()


def log_counts(counts: pd.DataFrame, min_names: int) -> None:
    """Log the per-date eligible count (QSM-3 acceptance) and warn where it is thin."""
    if counts.empty:
        log.warning("No eligibility rows produced.")
        return
    e = counts["eligible"]
    log.info(
        "Eligible names per rebalance date: min %d, median %d, max %d over %d dates",
        e.min(),
        int(e.median()),
        e.max(),
        len(counts),
    )
    thin = counts[e < min_names]
    if not thin.empty:
        log.warning(
            "%d of %d rebalance dates have fewer than %d eligible names (first %s, last %s)",
            len(thin),
            len(counts),
            min_names,
            thin["date"].iloc[0].date(),
            thin["date"].iloc[-1].date(),
        )
    for row in counts.itertuples():
        log.debug("eligible %s: %d of %d listed", str(row.date)[:10], row.eligible, row.listed)


# ---------------------------------------------------------------------------
# persistence and use
# ---------------------------------------------------------------------------


# EODHD mixes GICS sector names with older Morningstar-style ones for the same sector.
SECTOR_ALIASES = {
    "Basic Materials": "Materials",
    "Technology": "Information Technology",
    "Healthcare": "Health Care",
    "Financial Services": "Financials",
    "Financial": "Financials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Industrial Goods": "Industrials",
}


def load_security_master(s: Settings) -> pd.DataFrame:
    path = Path(s.data.security_master_path)
    if not path.exists():
        return pd.DataFrame()
    master = pd.read_parquet(path)
    master["sector"] = master["sector"].replace(SECTOR_ALIASES)
    return master


def build_asx_eligibility(s: Settings) -> pd.DataFrame:
    """Compute, persist and summarise eligibility for every rebalance date."""
    from ..store import load_prices

    prices = load_prices(s)
    if prices.empty:
        raise RuntimeError("No prices in store -- run `csfm ingest asx-prices` first.")
    prices["symbol"] = prices["symbol"].astype(str)
    master = load_security_master(s)
    if master.empty:
        raise RuntimeError("No security master -- run `csfm ingest asx-master` first.")
    base = Path(s.data.fundamentals_dir)
    shares = read_parquet_dataset(base / "shares")
    income = read_parquet_dataset(base / "income")
    if shares.empty:
        log.warning("No share counts ingested: every name will fail 'no_mcap'.")

    start, end = pd.Timestamp(s.universe.start_date), pd.Timestamp(s.universe.end_date)
    cal = pd.DatetimeIndex(np.sort(prices["date"].unique()))
    rebal = rebalance_dates(cal[(cal >= start) & (cal <= end)], s.universe.rebalance_freq)
    elig = compute_pit_eligibility(prices, shares, master, income, rebal, s)

    out_dir = Path(s.data.features_dir) / ELIGIBILITY_DIR
    if out_dir.exists():
        shutil.rmtree(out_dir)
    write_parquet_partitioned(elig.assign(year=elig["date"].dt.year), out_dir, ["year"])

    counts = eligibility_counts(elig)
    counts_path = Path(s.data.universe_counts_path)
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(counts_path, index=False)
    log_counts(counts, s.universe.pit.min_eligible_names)
    log.info("Wrote eligibility -> %s and counts -> %s", out_dir, counts_path)
    return elig


def load_eligibility(s: Settings) -> pd.DataFrame:
    elig = read_parquet_dataset(Path(s.data.features_dir) / ELIGIBILITY_DIR)
    if elig.empty:
        return elig
    elig["date"] = pd.to_datetime(elig["date"])
    elig["symbol"] = elig["symbol"].astype(str)
    return elig


def eligible_mask(index: pd.MultiIndex, elig: pd.DataFrame) -> np.ndarray:
    """Boolean mask over a ``(date, symbol)`` index: eligible at the latest rebalance <= date.

    A name's status is fixed at each rebalance date and carried forward until
    the next one, so a daily row never uses information from after its own date.
    Dates before the first rebalance are not eligible.
    """
    rebal = pd.DatetimeIndex(np.sort(elig["date"].unique()))
    dates = pd.DatetimeIndex(index.get_level_values("date"))
    last = rebal.searchsorted(dates, side="right") - 1
    ok = last >= 0
    stamped = pd.MultiIndex.from_arrays(
        [rebal[np.where(ok, last, 0)], index.get_level_values("symbol").astype(str)]
    )
    keep = pd.MultiIndex.from_frame(elig.loc[elig["eligible"], ["date", "symbol"]])
    return ok & stamped.isin(keep)
