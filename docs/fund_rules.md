# Fund rules (pre-registered)

Written and committed on 2026-12-05, **before** any backtest under these rules was run.
The 2021-2026 test period may not be used to tune them. Any rule changed after results
are seen is logged at the bottom with the reason and the result before the change.

The mandate imitates the Datt Capital Small Companies Fund. Numbers marked *assumption*
are ours, not Datt's.

## Mandate

| Item | Rule |
|---|---|
| Universe | ASX listed companies outside the top 100 by market cap, point in time (`csfm universe build`) |
| Fund size | A$50m, held constant for liquidity and cost purposes (*assumption*) |
| Holdings | 15 to 25 names |
| Review | Monthly, first trading day of the month |
| Trading | Decided on the review day's close; traded at the **next** trading day's close |
| Model target | 12-month (252 trading day) forward return; walk-forward refit each year from 2018 |
| Test period | January 2021 to November 2026 |

## Selection

- Rank eligible stocks on the **average of the last 3 monthly scores**.
- **Buy** a stock when it ranks in the top 20.
- **Sell** a holding when it ranks below 50, or stops being eligible.
- If more than 25 names qualify to be held, sell the lowest ranked.

## Weights

- 90% invested, **10% cash** target earning the RBA cash rate. Cash may drift between 5% and 15%.
- Equal weight across holdings, unless the best-ideas test passes (below), in which case:
  top 5 at 8% each, next 10 at 3.5% each, the rest share what is left (about 2.1% each).
- **Best-ideas test:** over January 2018 to December 2020, before the test period, the model's
  top 5 must beat its ranks 6 to 20 (monthly holding-period returns) with a t-stat above 1.5.
  Decided once, by this rule. A model with no scores before 2021 (LightGBM) has no test and is
  equal weight. *Changed 2026-12-09; see the change log.*

## Hard limits

| Risk | Limit |
|---|---|
| Single position | at most 8% when bought; trimmed back to target if it drifts above 10% |
| Sector | at most 50% of the fund in one GICS sector |
| Liquidity | no position larger than 10 trading days at 20% of its 60-day median daily value traded |
| Explorers (if included) | pre-revenue miners and biotechs at most 3% each and 40% in total |

When a limit stops a stock reaching its target weight, the shortfall goes to cash up to
the 15% ceiling; beyond that it is shared across the other holdings pro rata, within their limits.

## Drift

Weights move with prices between reviews. At a review, a holding is traded only if it enters,
exits, is more than 1.5 percentage points from its target, or breaks a hard limit.

## Stop-loss (review trigger)

A holding that is down 25% or more from its average cost, or 20% or more behind the
benchmark over the last 3 months, is re-checked at the review: sold if its rank is below 30,
kept otherwise. Every trigger is logged with what happened next.

## Explorers

Run the fund with pre-revenue miners and biotechs excluded and included over January 2018 to
December 2020, before the test period, using only prices known by then. Include them only if
the included run is **no worse after costs and fees** (`csfm fund-explorers`).
*Changed 2026-12-09; see the change log.*

## Costs

| Cost | Rule |
|---|---|
| Brokerage | 10 bps of value traded |
| Spread | half the 20-day Corwin-Schultz spread estimate, at least 20 bps |
| Impact | 0.5 x daily volatility (60-day) x sqrt(share of daily volume) |
| Execution | trades split over up to 10 days at no more than 20% of daily volume |

A second run with all costs doubled is always reported.

## Benchmark and fees

- **Benchmark:** a self-built total-return Small Ordinaries proxy: companies ranked about 101 to 300
  by market cap each month, weighted by market cap, dividend-adjusted, delistings included.
  (EODHD has only the price index, AXSO, which is used as a cross-check.)
- **Fees (Datt Class A):** 1.54% a year management, accrued monthly; 20.5% of outperformance over
  the benchmark, settled once a year (30 June) above a high-water mark. Results are always shown
  **before and after fees**.

## Pass or fail

Over January 2021 to November 2026, after costs and fees:

1. The fund's compound annual return beats the benchmark's, and
2. every rolling 3-year (36-month) return of the fund is positive.

Also reported: growth of $10,000, worst drawdown, longest time below a previous peak,
rolling 3-year returns against the benchmark, and the t-stat of monthly excess returns.
A fail is reported as a fail.

## Reported, not constrained

Beta, size, value, momentum and volatility exposures; sector weights; concentration
(top 5 weight, effective number of names); liquidity (share of the fund saleable in 1, 5, 10
and 20 days); turnover and costs; stop-loss triggers.

## Random-score test

Added on 2026-12-08, after the fund results above were known (v4: fail) and **before** any
random-score fund was run. It adds a reported test; no rule above changes.

**Question:** does the model's ranking add anything beyond the rules, the universe and the costs?

**Funds tested:** the fund these rules select, and the LightGBM fund without explorers. For
v4 the rules select the composite score with explorers included: no worse after costs and
fees (-1.9% vs -2.8% a year) and closer to Datt's sector mix (distance 0.738 vs 0.886). That
choice used the test period; since 2026-12-09 the rules select the fund without explorers
(see the change log).

**Method:** 200 random-score funds, seeds 0 to 199. Each stock gets a score that carries over
from month to month, `z_t = rho * z_(t-1) + sqrt(1 - rho^2) * noise`, where `rho` is the model's
average month-to-month rank correlation of its raw scores (stocks scored in both months).
Scores exist only where the model has a score (eligible stocks). Everything else is the real
fund's: 3-month smoothing and ranking, every rule above, universe, prices, costs, benchmark,
cash rate and weighting.

**Measures:** compound annual return before costs (each month's trading cost added back to
that month's return), after costs, after fees, and after fees minus the benchmark. The real
fund's percentile is the share of random funds whose return is below it.

**Reading:** the model adds value only if the real fund's return **before costs** beats at
least 95% of the random funds. Otherwise the return before costs is attributed to the rules
and the universe, not the model.

**Also reported, not tested:** the random funds' median turnover next to the real fund's; the
fund at A$10m, 25m, 50m, 100m and 250m; costs split into brokerage, spread and impact; and
turnover split into entries, exits (by reason) and resizes.

## Volatility test

Added on 2026-12-08, after the random-score test results were known and **before** any fund
below was run. It adds a reported test; no rule above changes.

**Why:** the fund these rules selected on 2026-12-08 (v4: composite score, explorers included) beat 98% of
random-score funds before costs (+9.6% a year against a 95th percentile of +8.4%). Its only
signal, `gap_size` (the absolute overnight return), is close to a volatility measure, and the
fund's average 60-day volatility exposure is +0.46. The random-score test cannot tell
stock-picking skill from a tilt towards volatile stocks.

**Question:** is the edge before costs more than a tilt towards volatile stocks?

**Scores tested**, each on the same stocks and dates as the composite, from the same processed
factor values:

1. **Volatility only:** `vol_60d`, higher volatility ranked better (the direction of the
   fund's tilt).
2. **Gap net of volatility:** the residual of `gap_size` after a least-squares regression on
   `vol_60d`, run separately on each date across the stocks scored that date.

**Method:** each score replaces the composite in the selected fund and goes through the
random-score test exactly as above: 200 random funds, seeds 0 to 199, with `rho` taken from
that score's own month-to-month persistence. Everything else is the selected fund's.

**Reading:** the composite's edge counts as more than a volatility tilt only if the **gap net
of volatility** fund beats at least 95% of its random funds before costs. Otherwise the edge
is attributed to volatility. The volatility-only fund is reported, not tested: its return
before costs and the share of its random funds it beats.

## Change log

### 2026-12-05: composite score added after LightGBM failed (commit e03aa39)

**Change:** a frozen composite score was added as an alternative to LightGBM. It is chosen
once, on January 2010 to December 2019 only: each factor's monthly rank IC against the
12-month return, Newey-West t-stat, kept if it survives Benjamini-Hochberg at 10% false
discovery rate, one factor per family, at most five, equal-weighted signed z-scores. If any
factor qualifies, the fund uses the composite; if none does, it stays on LightGBM.

**Why:** LightGBM showed no out-of-sample skill (run `fund12m`: test rank IC -0.05).

**Result before the change:** LightGBM fund, after costs and fees, -5.5% a year without
explorers and -2.5% with them (the explorer test picked "with"), against +1.9% for the
benchmark. Fail.

**Disclosure:** single-factor ICs over 2021-2026 were looked at while diagnosing LightGBM.
The selection window cannot see them, but the decision to add a composite was made after
seeing the test period.

### 2026-12-05 to 2026-12-07: data fixes changed which fund the rules pick

Not rule changes, but each one changed the outcome of a pre-registered decision, so all are
listed. Each fix is its own commit, with the bug it fixes.

| Runs | Data | Score the rules pick | Explorer test | Fund after costs and fees |
|---|---|---|---|---|
| `fund12m*` | before the fixes | LightGBM (no factor qualified) | included | -2.5% a year |
| `v3_*` | stray price rows removed (3c7e7b2) | composite | excluded (-2.4% vs -2.1%) | -2.1% a year |
| `v4_*` | also sector names and partition rewrites (15c1fe4) | composite | included (-1.9% vs -2.8%; distance 0.738 vs 0.886) | -1.9% a year |

- After the price fix, factors began to pass the selection rule (`v2`: four signals; `v3` and
  `v4`: three without explorers). With explorers the rule picks one signal only,
  `gap_size`: the absolute overnight return (previous close to that day's open).
- The benchmark is +1.9% a year in `fund12m` and +1.8% in `v3` and `v4`.
- `v3` was run on 2026-12-07 while the 15c1fe4 fixes were still being made. `v4` has all
  of them and is the reported result.
- Every version fails.

### 2026-12-08: random-score test added (commit 8ec0ac6)

A reported test, added before it was run; no rule changed. See "Random-score test" above.

### 2026-12-08: volatility test added

A reported test, added before it was run; no rule changed. See "Volatility test" above.

### 2026-12-08: follow-up test, scores averaged over 12 months

Written and committed after the v4 results and the random-score test were known, and
**before** this variant was run. It is a disclosed follow-up; the reported result stays the
v4 fund above.

**Change:** rank on the average of the last **12** monthly scores instead of 3
(`fund.score_smoothing: 12`). Every other rule is unchanged.

**Why:** the model predicts 12-month returns, but the v4 fund replaces about a third of its
holdings every month, so a stock is held for about 3 months on average. Its picks earned
+9.6% a year before costs and trading cost about 9.6% a year. Averaging scores over 12 months
matches the holding period to the model's target. The 12 comes from the target, not from
trying values: no other value will be run.

**Fund tested:** the fund the rules picked in v4: composite score, explorers included, A$50m.
The explorer decision is not re-run; the best-ideas rule is applied as written.

**Runs** (all with `CSFM_FUND__SCORE_SMOOTHING=12 CSFM_DATA__FEATURES_DIR=data/features_explorers`):

- `csfm fund --run-id v4_explorers --model composite --tag fund_composite_s12`
- the same with `--cost-multiplier 2 --tag fund_composite_s12_costx2`
- the random-score test, whose random funds also average their scores over 12 months:
  `run_check(get_settings(), "v4_explorers", "composite", tag="check_s12_composite")` from
  Python, as `csfm fund-check` has no output-folder option (corrected after commit 17d7e27;
  the method is unchanged)

**Reading:** the same pass or fail rules and the same random-score bar as above. The result is
reported whatever it is.

**Disclosure:** the change was chosen after seeing that trading costs erased the v4 fund's
edge over 2021-2026, so a pass here is weaker evidence than a pass under the original rules.

**Result (run 2026-12-08 to 09): fail, narrowly.**

| | v4, 3-month average | 12-month average |
|---|---|---|
| Before costs, a year | +9.6% | +9.9% |
| Trading costs, a year | 9.6% | 6.1% |
| After costs and fees, a year | -1.9% | +1.7% |
| Benchmark, a year | +1.8% | +1.8% |
| Growth of $10,000 (benchmark $11,131) | $8,927 | $11,073 |
| Worst rolling 3-year return | -27.0% | -27.0% |
| Monthly turnover | 68% | 40% |
| Costs doubled, after fees | -11.2% | -4.5% |
| Random funds beaten before costs (bar 95%) | 98% | 96.5% |

- Fails both rules: 0.1 points a year behind the benchmark (t-stat of monthly excess returns
  +0.20), and the worst 3-year stretch is still -27%.
- The ranking still beats the random funds, which also average over 12 months.
- Turnover fell less than the 12-month target implies. Sales on rank fell from 19% to 4% of
  the fund a month, but buying new top-20 names still turns over 19% a month, matched mostly
  by cuts back to 25 names (7%) and stocks leaving the universe (5%).
- Reported, not used (the rules fix A$50m): after costs and fees A$10m +2.5%, A$25m +2.0%,
  A$100m +1.5%, A$250m +3.2% a year.
- Outputs: `runs/v4_explorers/fund_composite_s12`, `fund_composite_s12_costx2`,
  `check_s12_composite`.

### 2026-12-09: LightGBM look-ahead removed from tuning and early stopping

Not a rule change: a leak fix. It does not touch the composite, so the fund these rules pick
and every result reported above are unchanged.

**Bug:** labels are 12-month returns, so a row dated in 2020 carries returns from 2021.
LightGBM's tuning window (2018 to 2020) kept those rows, so its cross-validation scored
parameters partly on test-period returns. In each yearly refit, the rows just before the
early-stopping slice had labels running into that slice.

**Fix:** a training row is used only if its label ends before the period it is judged on:
before January 2021 for tuning, before the early-stopping slice in each refit. The tuning
window now ends at December 2019. A label spans at most 369 calendar days in our data;
the purge is 380.

**Impact:** every reported LightGBM run used the default parameters, not Optuna, so the leak
never chose a parameter. It did move each refit's early stopping.

| `v4_base` (no explorers) | before | after (`v4_base_purged`) |
|---|---|---|
| Tuning cross-validation rank IC | 0.030 | 0.010 |
| Test rank IC, 2021-2026 | -0.008 | -0.005 |

LightGBM still shows no out-of-sample skill. Its fund and random-score test were not re-run.

### 2026-12-09: best-ideas and explorer decisions made before the test period

**Change:** both decisions now use January 2018 to December 2020 only, from prices known by
the end of 2020 (`csfm fund-explorers`, and `pre_test_market` in `portfolio/fund.py`).

- **Best-ideas test.** Was: "over the test period, the model's top 5 must beat its ranks 6 to
  20 (monthly holding-period returns) with a t-stat above 1.5". Now the same test over 2018 to
  2020. LightGBM has no scores before 2021, so it has no test and stays equal weight.
- **Explorers.** Was: include them only if the included run is no worse after costs and fees
  over the test period **and** its sector mix over the final 12 months is closer to Datt's
  October 2026 report. Now: no worse after costs and fees over 2018 to 2020. The sector-mix
  condition is dropped: Datt's Small Companies Fund launched in late 2023, so no mix existed
  in 2020, and its 2026 mix reflects what worked in 2021-2026.

**Why:** both decisions read test-period results, so the fund run from January 2021 depended
on returns up to November 2026. A manager in 2021 could not have made them.

**Disclosure:** written after every result above was known. The 2018 start is the LightGBM
training window (before 2018 the universe is survivors only); no other window was run. The
composite's signals were chosen on 2010 to 2019, so 2018 to 2020 is partly in-sample for it.

**Decisions:**

| Decision | On the test period (before) | On 2018 to 2020 (now) |
|---|---|---|
| Best-ideas t-stat, without explorers | 0.84: equal | 1.22: equal |
| Best-ideas t-stat, with explorers | -1.30: equal | -0.55: equal |
| Explorers, after costs and fees a year | with -1.9%, without -2.8%: **include** | with -3.2%, without +4.5%: **exclude** |

**Result: still fails.** The rules now select the composite **without** explorers (`v4_base`,
equal weight, the same fund as `v4_base/fund_composite`):

| 2021-2026 | Before: with explorers | Now: without |
|---|---|---|
| Before costs, a year | +9.6% | +3.4% |
| Trading costs, a year | 9.6% | 4.6% |
| After costs and fees, a year | -1.9% | -2.8% |
| Benchmark, a year | +1.8% | +1.8% |
| Growth of $10,000 (benchmark $11,131) | $8,927 | $8,440 |
| Worst rolling 3-year return | -27.0% | -28.4% |
| Monthly turnover | 68% | 32% |
| Costs doubled, after fees | -11.2% | -6.9% |
| Random funds beaten before costs (bar 95%) | 98% | pending: run in progress |

- The volatility test and the 12-month follow-up were run on the fund with explorers; they
  stay as reported and are not re-run for the fund without them.
- Outputs: `runs/v4_explorers/explorer_decision.json`, `runs/v4_base/fund_composite_pit`,
  `fund_composite_pit_costx2`, `check_composite`.
