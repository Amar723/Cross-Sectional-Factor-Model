# ASX universe, data and liquidity filters

This is the design note for tickets QSM-2 (source ASX prices and fundamentals) and QSM-3
(build the ASX universe and liquidity filters). Read the **Status** section first: the code is
tested on synthetic data only, and nothing here has been run against a live vendor feed.

## Status

| Piece | State |
|---|---|
| Report-date fundamentals (a value is usable from the day after the company reported it) | Built, tested |
| Half-yearly statements (second half derived as full year minus first half) | Built, tested |
| Point-in-time market cap (price times the share count published by that day) | Built, tested |
| Point-in-time universe, liquidity floors, pre-revenue flags, per-date counts | Built, tested |
| EODHD adapter and generic CSV import | Built, tested on hand-written payloads and files |
| Vendor choice, 10 years of history, five known delistings present | **Not yet checked**: needs real data, then `csfm data audit` |

Unverified assumptions, each of which can change the result:

- The ASX exchange code `AU` (`eodhd.exchange_code`) is confirmed by EODHD's public exchange page (tickers like `BHP.AU`), but no API call has been made yet.
- EODHD documents a `filing_date` on every statement, but not that ASX statements carry it, and not
  how half-yearly reporters appear (as six-month rows in `quarterly`, or not at all).
- The delisted codes in `universe.delisting_spot_check` and the benchmark `XSO` are from memory.
- The A$2m position size is an assumption, not Datt Capital's figure.

## What "the universe" means

Listed companies outside the ASX 100, matching the Datt Capital Small Companies Fund description.
Two different things are called a universe in the code:

1. **Coverage universe** (`data/universe.parquet`): every common-stock listing in the security
   master, so ingestion knows what to download and which sector each name has.
2. **Eligibility table** (`features/universe_pit/`): per rebalance date, which names could have
   been held, using only information known on that date. This is what features and the backtest
   use. Build it with `csfm universe build`.

### ASX 100 exclusion

S&P publishes the real ASX 100 constituents but the data stores don't carry them, so the exclusion is
approximated: rank every priced name by point-in-time market cap and drop the top 100. A name already
in the index stays in until it falls below rank 100 plus a buffer (`index_rank_buffer`, default 10), and
a name outside only enters above rank 100 minus the buffer. That mimics the index's reluctance to churn.
This is a proxy, not S&P's rule. Swap in real constituents if a vendor provides them.

## EODHD plans and limits

Prices and fundamentals are separate EODHD products, so a full download needs both for a month:
EOD Historical (about US$19.99) and Fundamentals (about US$59.99). The Fundamentals plan does not
include price history. The free plan allows 20 API calls a day, one year of end-of-day prices and
no fundamentals, so it can only check response shapes on a few tickers. A fundamentals request
costs 10 API calls and paid plans allow 100,000 a day, so a few thousand symbols fit in a day.
Prices are as seen on EODHD's pricing and limits pages on 3 Dec 2026; check them before paying.

## Floors and why

All three come from one assumed position size (`position_size`, A$2m) and are overridable.

| Floor | Value | Reasoning |
|---|---|---|
| Minimum market cap | A$100m | A position should be at most 2% of the company: A$2m / 0.02 |
| Minimum median daily value traded | about A$1.33m | Build the position in at most 10 days at 15% of volume: A$2m / (0.15 x 10) |
| Minimum price | A$0.50 | The ASX tick is 0.5c above 10c, so a 50c stock has a tick of 1% |
| Minimum listing age | 120 trading days | Enough history for the price factors and a stable volume estimate |
| Traded days | 80% of the last 60 days with volume | Screens out names that barely trade |
| Days since last trade | at most 5 | Suspended and stale names can't be bought |

Traded value is `adj_close x volume`. EODHD's volume is split-adjusted but its raw close is not, so the
adjusted close is the only price that matches the volume basis. It understates value by the cumulative
dividend factor, which is conservative.

A name that fails several rules gets one reason, in this order: `no_mcap`, `asx100`, `new_listing`,
`min_mcap`, `min_price`, `min_adv`, `stale`, `sparse`, `pre_revenue`. The `reason` column and the
`out_*` columns in `data/universe_pit_counts.csv` show where names are lost.

## Pre-revenue miners and biotechs

Every row carries `is_resource`, `is_biotech` and `is_pre_revenue` flags. A name is flagged when its
sector or industry matches the configured lists or keywords **and** its trailing twelve-month revenue,
as reported by that date, is below `pre_revenue_threshold` (A$1m; a missing figure counts as zero).
By default flagged names are excluded (`exclude_pre_revenue_resources_biotech`). Turn it off to keep
them and model them separately; the flags stay on.

Caveats: sector labels are the vendor's current ones, not as of each date, so a company that changed
sector is classified by its latest label. The keyword lists are a heuristic.

## Point-in-time rules

- "Known on day t" means known at the close of day t, the repo's convention.
- A statement is usable from `report_date + 1 day`. If the report date is missing, or earlier than the
  period end (bad data), it falls back to `period_end + 90 days`.
- Share counts update only at report dates, so dilution between reports is invisible. Market cap
  uses the latest published count times that day's raw close.
- Restated figures: the first-reported value is kept. If the vendor only serves restated history,
  that restatement is already in the data and can't be undone here.
- A name's status is decided at each rebalance date and carried forward to the next, so a daily
  row never uses information from after its own date. A test truncates the data at a date and checks
  the earlier decisions don't change.
- Statements in a currency other than AUD are dropped, not converted.

## Using it

```bash
# put EODHD_API_KEY=... in .env (git-ignored), or export it; or use `ingest asx-files` with exports
csfm ingest asx-master                  # active + delisted symbol lists
csfm ingest asx-prices                  # daily prices incl. delisted names
csfm ingest asx-fundamentals            # statements with report dates
csfm data audit                         # QSM-2 acceptance checks; exits 1 on a fail
csfm universe build                     # per-rebalance eligibility and counts
csfm features build                     # features for eligible names only
```

Vendor exports (Norgate, SIRCA, Morningstar DatAnalysis, any CSV):

```bash
csfm ingest asx-files --master master.csv --map "Code=symbol" \
  --prices prices/ --map "Unadjusted Close=close" --map "Close=adj_close" \
  --fundamentals fundamentals.csv
```

Every vendor column must map to its own canonical name; two columns landing on one name is an error.

## What `csfm data audit` checks

| Check | Passes when |
|---|---|
| history | at least 10 years of daily prices |
| benchmark | the benchmark series (`XSO`) is in the price store |
| survivorship | at least 5% of symbols stop trading before the data ends |
| delistings | at least 5 of the 7 named delisted companies are present and stop trading |
| ticker_reuse | warns on symbols with a 180+ day gap (reused codes, long suspensions) |
| market_cap | warns on one-day market-cap moves above e-fold, by rows or by symbols |
| reporting | at least 90% of statements have a report date |
| security_master | the master is present |

## Known limits

- The cost model (QSM-25) uses a smoothed Corwin-Schultz spread and 20-day ADV. ASX small-cap
  spreads and impact are larger than its defaults assume, and shorting small caps is probably not
  feasible, so a long-only top-bucket versus benchmark view is the realistic one.
- The risk-free rate is left at 2%.
- A single-letter or reused code can point at two companies. The audit warns on long gaps but can't
  tell them apart; the ISIN column helps if the vendor supplies it.
