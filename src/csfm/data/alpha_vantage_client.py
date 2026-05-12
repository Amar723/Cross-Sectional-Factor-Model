"""Throttled, cached Alpha Vantage client + ingestion entry points.

Design:

* :class:`RateLimiter` keeps a JSON file with per-minute and per-day call
  counters that survive process restarts -- so a re-run never busts the
  free-tier 25/day limit.
* :class:`AlphaVantageClient` wraps requests with tenacity retries, parses
  CSV/JSON appropriately, and writes raw responses + a parquet projection
  to disk keyed by ``(function, symbol, params_hash)``.
* High-level helpers (``ingest_fundamentals``, ``ingest_news``,
  ``ingest_insider``) iterate the AV-curated subset and respect a
  per-invocation ``max_calls`` cap.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..config import Settings
from ..logging_setup import get_logger
from .store import ensure_dirs, write_parquet_partitioned

log = get_logger(__name__)


class AlphaVantageError(RuntimeError):
    """Raised on AV API errors (rate-limit, key, or response error)."""


class RateLimitedError(AlphaVantageError):
    """Raised when the local rate limiter blocks a call."""


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class RateLimiter:
    """Persistent token bucket: per-minute and per-day caps.

    State is JSON-serialised to ``<cache_dir>/av_rate_limit.json`` so it
    survives across CLI invocations. Each call records its UTC timestamp; we
    prune timestamps older than 60s and 86_400s and check both caps before
    allowing a new request.
    """

    def __init__(self, cache_dir: str | Path, per_minute: int, per_day: int) -> None:
        self._path = Path(cache_dir) / "av_rate_limit.json"
        self.per_minute = per_minute
        self.per_day = per_day
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[float]:
        if not self._path.exists():
            return []
        try:
            data = json.loads(self._path.read_text())
            return list(data.get("calls", []))
        except (json.JSONDecodeError, OSError):
            return []

    def _save(self, calls: list[float]) -> None:
        self._path.write_text(json.dumps({"calls": calls}))

    def _prune(self, calls: list[float], now: float) -> list[float]:
        return [t for t in calls if now - t <= 86_400]

    def remaining_today(self) -> int:
        now = time.time()
        calls = self._prune(self._load(), now)
        return max(0, self.per_day - len(calls))

    def acquire(self, block: bool = True) -> None:
        """Wait until a call slot is free, or raise :class:`RateLimitedError`."""
        while True:
            now = time.time()
            calls = self._prune(self._load(), now)
            in_last_min = sum(1 for t in calls if now - t < 60)
            in_last_day = len(calls)
            if in_last_day >= self.per_day:
                raise RateLimitedError(
                    f"Daily AV cap hit: {in_last_day}/{self.per_day} used in the last 24h"
                )
            if in_last_min < self.per_minute:
                calls.append(now)
                self._save(calls)
                return
            if not block:
                raise RateLimitedError(f"Per-minute AV cap hit: {in_last_min}/{self.per_minute}")
            wait = max(0.1, 60 - (now - min(t for t in calls if now - t < 60)))
            log.info("AV rate limit (%d/min) reached, sleeping %.1fs", self.per_minute, wait)
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

# JSON endpoints we use.
JSON_FUNCTIONS = {
    "OVERVIEW",
    "INCOME_STATEMENT",
    "BALANCE_SHEET",
    "CASH_FLOW",
    "EARNINGS",
    "NEWS_SENTIMENT",
    "INSIDER_TRANSACTIONS",
    "TIME_SERIES_DAILY_ADJUSTED",
}
# CSV endpoints.
CSV_FUNCTIONS = {"LISTING_STATUS"}


class AlphaVantageClient:
    """Thin requests wrapper with rate limiting, retries, and a disk cache."""

    def __init__(self, s: Settings) -> None:
        self.s = s
        self.cfg = s.alpha_vantage
        ensure_dirs(s)
        self._cache_dir = Path(s.data.cache_dir) / "alpha_vantage"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._limiter = RateLimiter(
            cache_dir=s.data.cache_dir,
            per_minute=self.cfg.requests_per_minute,
            per_day=self.cfg.requests_per_day,
        )
        self._session = requests.Session()

    # ------- cache key / paths -------

    @staticmethod
    def _hash(params: dict[str, Any]) -> str:
        canonical = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]

    def _cache_path(self, function: str, params: dict[str, Any]) -> Path:
        symbol = str(params.get("symbol", "_global_"))
        h = self._hash(params)
        suffix = "csv" if function in CSV_FUNCTIONS else "json"
        return self._cache_dir / function / symbol / f"{h}.{suffix}"

    def _meta_path(self, cache_path: Path) -> Path:
        return cache_path.with_suffix(cache_path.suffix + ".meta")

    def _is_cache_fresh(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        meta = self._meta_path(cache_path)
        if not meta.exists():
            return False
        try:
            ts = datetime.fromisoformat(json.loads(meta.read_text())["timestamp"])
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            return False
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        age = datetime.now(UTC) - ts
        return age < timedelta(days=self.cfg.cache_ttl_days)

    def _write_cache(self, cache_path: Path, content: bytes) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(content)
        self._meta_path(cache_path).write_text(
            json.dumps({"timestamp": datetime.now(UTC).isoformat()})
        )

    # ------- HTTP -------

    @retry(
        reraise=True,
        retry=retry_if_exception_type((requests.RequestException, AlphaVantageError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
    )
    def _http_get(self, params: dict[str, Any]) -> bytes:
        if not self.cfg.api_key:
            raise AlphaVantageError(f"Set the {self.cfg.api_key_env} env var to your free AV key.")
        params = {**params, "apikey": self.cfg.api_key}
        self._limiter.acquire(block=True)
        resp = self._session.get(self.cfg.base_url, params=params, timeout=30)
        resp.raise_for_status()
        body = resp.content
        # AV signals errors via JSON body even on 200.
        if resp.headers.get("Content-Type", "").startswith("application/json"):
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as e:
                raise AlphaVantageError(f"Bad JSON: {e}") from e
            if isinstance(payload, dict):
                for key in ("Error Message", "Information", "Note"):
                    if key in payload:
                        msg = str(payload[key])
                        if "rate limit" in msg.lower() or "premium" in msg.lower():
                            raise RateLimitedError(msg)
                        if key == "Error Message":
                            raise AlphaVantageError(msg)
        return body

    # ------- public API -------

    def fetch(self, function: str, **params: Any) -> Any:
        """Fetch ``function`` with optional ``symbol``, ``state``, etc.

        Returns parsed JSON dict (for JSON endpoints) or a DataFrame
        (for CSV endpoints). Cached on disk.
        """
        if function not in JSON_FUNCTIONS | CSV_FUNCTIONS:
            raise ValueError(f"Unknown AV function: {function}")
        all_params = {
            "function": function,
            **params,
            "datatype": "csv" if function in CSV_FUNCTIONS else "json",
        }
        cache_path = self._cache_path(function, all_params)
        if self._is_cache_fresh(cache_path):
            body = cache_path.read_bytes()
        else:
            body = self._http_get(all_params)
            self._write_cache(cache_path, body)
        if function in CSV_FUNCTIONS:
            return pd.read_csv(io.BytesIO(body))
        return json.loads(body)

    def remaining_today(self) -> int:
        return self._limiter.remaining_today()


# ---------------------------------------------------------------------------
# Parsing helpers (AV JSON -> tidy dataframes)
# ---------------------------------------------------------------------------


def _to_float(v: Any) -> float:
    if v in (None, "", "None", "-"):
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def parse_overview(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    if not payload or "Symbol" not in payload:
        return pd.DataFrame()
    flat = {k: payload.get(k) for k in payload}
    flat["symbol"] = symbol
    flat["asof_date"] = pd.Timestamp(date.today())
    return pd.DataFrame([flat])


def _parse_statement(symbol: str, payload: dict[str, Any], stmt: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key in ("annualReports", "quarterlyReports"):
        for r in payload.get(key, []) or []:
            row = {
                k: _to_float(v) if k not in ("fiscalDateEnding", "reportedCurrency") else v
                for k, v in r.items()
            }
            row["symbol"] = symbol
            row["statement"] = stmt
            row["frequency"] = "annual" if key == "annualReports" else "quarterly"
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["fiscalDateEnding"] = pd.to_datetime(df["fiscalDateEnding"], errors="coerce")
    return df


def parse_income_statement(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    return _parse_statement(symbol, payload, "income")


def parse_balance_sheet(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    return _parse_statement(symbol, payload, "balance")


def parse_cash_flow(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    return _parse_statement(symbol, payload, "cashflow")


def parse_earnings(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in payload.get("annualEarnings", []) or []:
        rows.append(
            {
                "symbol": symbol,
                "frequency": "annual",
                "fiscalDateEnding": r.get("fiscalDateEnding"),
                "reportedEPS": _to_float(r.get("reportedEPS")),
                "estimatedEPS": float("nan"),
                "surprise": float("nan"),
                "surprisePercentage": float("nan"),
                "reportedDate": r.get("fiscalDateEnding"),
            }
        )
    for r in payload.get("quarterlyEarnings", []) or []:
        rows.append(
            {
                "symbol": symbol,
                "frequency": "quarterly",
                "fiscalDateEnding": r.get("fiscalDateEnding"),
                "reportedDate": r.get("reportedDate"),
                "reportedEPS": _to_float(r.get("reportedEPS")),
                "estimatedEPS": _to_float(r.get("estimatedEPS")),
                "surprise": _to_float(r.get("surprise")),
                "surprisePercentage": _to_float(r.get("surprisePercentage")),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["fiscalDateEnding"] = pd.to_datetime(df["fiscalDateEnding"], errors="coerce")
    df["reportedDate"] = pd.to_datetime(df["reportedDate"], errors="coerce")
    return df


def parse_news_sentiment(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for f in payload.get("feed", []) or []:
        ticker_sent = {ts.get("ticker"): ts for ts in f.get("ticker_sentiment", []) or []}
        ts = ticker_sent.get(symbol, {})
        rows.append(
            {
                "symbol": symbol,
                "time_published": pd.to_datetime(
                    f.get("time_published"), errors="coerce", utc=True
                ),
                "title": f.get("title"),
                "source": f.get("source"),
                "overall_sentiment_score": _to_float(f.get("overall_sentiment_score")),
                "overall_sentiment_label": f.get("overall_sentiment_label"),
                "ticker_sentiment_score": _to_float(ts.get("ticker_sentiment_score")),
                "ticker_sentiment_label": ts.get("ticker_sentiment_label"),
                "relevance_score": _to_float(ts.get("relevance_score")),
            }
        )
    return pd.DataFrame(rows)


def parse_insider(symbol: str, payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in payload.get("data", []) or []:
        rows.append(
            {
                "symbol": symbol,
                "transaction_date": pd.to_datetime(r.get("transaction_date"), errors="coerce"),
                "executive": r.get("executive"),
                "executive_title": r.get("executive_title"),
                "security_type": r.get("security_type"),
                "acquisition_or_disposal": r.get("acquisition_or_disposal"),
                "shares": _to_float(r.get("shares")),
                "share_price": _to_float(r.get("share_price")),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Subset selection (top-N by ADV)
# ---------------------------------------------------------------------------


def _select_av_subset(s: Settings) -> list[str]:
    """Pick top-N tickers by 60d average dollar volume from current prices."""
    from .store import duckdb_conn

    n = s.universe.subset_top_n_by_adv
    lookback = s.universe.subset_lookback_days
    with duckdb_conn(s, read_only=False) as con:
        try:
            df = con.execute(
                f"""
                WITH last_n AS (
                    SELECT symbol, date, close, volume,
                           ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) AS rn
                    FROM v_prices
                )
                SELECT symbol, AVG(close * volume) AS adv
                FROM last_n WHERE rn <= {lookback}
                GROUP BY symbol HAVING adv > 0
                ORDER BY adv DESC
                LIMIT {n}
                """
            ).df()
        except Exception:
            return []
    return df["symbol"].astype(str).tolist()


# ---------------------------------------------------------------------------
# Ingestion entry points
# ---------------------------------------------------------------------------


def _budget(client: AlphaVantageClient, max_calls: int | None) -> int:
    return min(client.remaining_today(), max_calls if max_calls is not None else 10**6)


def _iter_with_budget(
    client: AlphaVantageClient,
    symbols: Iterable[str],
    max_calls: int | None,
) -> Iterable[str]:
    budget = _budget(client, max_calls)
    for used, sym in enumerate(symbols):
        if used >= budget:
            log.info("AV budget exhausted (%d calls); stopping.", used)
            return
        yield sym


def ingest_fundamentals(s: Settings, max_calls: int | None = None) -> int:
    """Pull OVERVIEW + INCOME/BALANCE/CASH_FLOW + EARNINGS for the AV subset.

    Each ticker burns up to 5 API calls (one per endpoint). Caches mean a
    re-run is free if the data is fresh.
    """
    client = AlphaVantageClient(s)
    subset = _select_av_subset(s)
    if not subset:
        log.warning("AV subset is empty (no prices ingested yet?). Skipping.")
        return 0

    overview, income, balance, cashflow, earnings = ([] for _ in range(5))
    used = 0
    budget = _budget(client, max_calls)
    for sym in subset:
        if used >= budget:
            break
        try:
            overview.append(parse_overview(sym, client.fetch("OVERVIEW", symbol=sym)))
            used += 1
            if used >= budget:
                break
            income.append(parse_income_statement(sym, client.fetch("INCOME_STATEMENT", symbol=sym)))
            used += 1
            if used >= budget:
                break
            balance.append(parse_balance_sheet(sym, client.fetch("BALANCE_SHEET", symbol=sym)))
            used += 1
            if used >= budget:
                break
            cashflow.append(parse_cash_flow(sym, client.fetch("CASH_FLOW", symbol=sym)))
            used += 1
            if used >= budget:
                break
            earnings.append(parse_earnings(sym, client.fetch("EARNINGS", symbol=sym)))
            used += 1
        except RateLimitedError as e:
            log.warning("AV rate-limited mid-ingest for %s: %s", sym, e)
            break
        except AlphaVantageError as e:
            log.warning("AV error for %s: %s", sym, e)
            continue

    out_dir = Path(s.data.fundamentals_dir)
    if overview := [o for o in overview if not o.empty]:
        write_parquet_partitioned(
            pd.concat(overview, ignore_index=True), out_dir / "overview", ["symbol"]
        )
    for name, frames in (
        ("income", income),
        ("balance", balance),
        ("cashflow", cashflow),
        ("earnings", earnings),
    ):
        frames = [f for f in frames if not f.empty]
        if frames:
            write_parquet_partitioned(
                pd.concat(frames, ignore_index=True), out_dir / name, ["symbol"]
            )
    return used


def ingest_news(s: Settings, max_calls: int | None = None) -> int:
    """Pull NEWS_SENTIMENT for the AV subset (1 call per ticker)."""
    client = AlphaVantageClient(s)
    subset = _select_av_subset(s)
    out: list[pd.DataFrame] = []
    used = 0
    for sym in _iter_with_budget(client, subset, max_calls):
        try:
            df = parse_news_sentiment(sym, client.fetch("NEWS_SENTIMENT", tickers=sym, limit=1000))
        except RateLimitedError as e:
            log.warning("AV rate-limited mid-news: %s", e)
            break
        except AlphaVantageError as e:
            log.warning("AV news error for %s: %s", sym, e)
            continue
        if not df.empty:
            out.append(df)
        used += 1
    if out:
        write_parquet_partitioned(
            pd.concat(out, ignore_index=True), Path(s.data.news_dir), ["symbol"]
        )
    return used


def ingest_insider(s: Settings, max_calls: int | None = None) -> int:
    """Pull INSIDER_TRANSACTIONS for the AV subset (1 call per ticker)."""
    client = AlphaVantageClient(s)
    subset = _select_av_subset(s)
    out: list[pd.DataFrame] = []
    used = 0
    for sym in _iter_with_budget(client, subset, max_calls):
        try:
            df = parse_insider(sym, client.fetch("INSIDER_TRANSACTIONS", symbol=sym))
        except RateLimitedError as e:
            log.warning("AV rate-limited mid-insider: %s", e)
            break
        except AlphaVantageError as e:
            log.warning("AV insider error for %s: %s", sym, e)
            continue
        if not df.empty:
            out.append(df)
        used += 1
    if out:
        write_parquet_partitioned(
            pd.concat(out, ignore_index=True), Path(s.data.insider_dir), ["symbol"]
        )
    return used


def fetch_listing_status(s: Settings, state: str = "delisted") -> pd.DataFrame:
    """Fetch the AV global listing-status table (1 API call). Cached locally."""
    client = AlphaVantageClient(s)
    df = client.fetch("LISTING_STATUS", state=state)
    if "delistingDate" in df.columns:
        df["delistingDate"] = pd.to_datetime(df["delistingDate"], errors="coerce")
    if "ipoDate" in df.columns:
        df["ipoDate"] = pd.to_datetime(df["ipoDate"], errors="coerce")
    return df
