# Cross-Sectional Factor Model

A cross-sectional stock ranker for ASX companies outside the ASX 100.
~60 alpha factors -> LightGBM (LambdaRank) + Temporal Fusion Transformer ->
portfolio construction -> backtest.

## Why this project

Reproduces the bias-correction style of recent ML cross-sectional ranking papers
(purged CV, point-in-time data, sector neutralisation, realistic transaction costs)
on ASX small caps, the market a small-cap manager actually trades. Data comes from
EODHD (prices, fundamentals, active and delisted symbol lists) or vendor CSV exports.

See [conf/config.yaml](conf/config.yaml) for the full configuration surface, and
[docs/asx_universe.md](docs/asx_universe.md) for the universe design, the liquidity
floors and what the real data looks like.

## Quick start

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install

# 2. data: put EODHD_API_KEY=... in .env (git-ignored), or import vendor CSVs
#    with `csfm ingest asx-files`
csfm ingest asx-master && csfm ingest asx-prices && csfm ingest asx-fundamentals
csfm data audit               # history, benchmark, delistings present, report dates
csfm universe build           # point-in-time eligibility + per-date counts

# 3. build factors and train
csfm features build
csfm train lgbm --optuna

# 4. backtest and report
csfm backtest
csfm report
```

Fundamentals are usable from the day after the company announced them (90 days after
the period end when no date is known), the model uses audited annual statements, and
value ratios use the market cap known on each day. EODHD's share-count history is
survivors-only before 2018, so training starts in 2018.

## Architecture

```
                  +----------------+
   EODHD prices > |                | ----> price/momentum/risk/liquidity (34)
                  |  Universe +    |
   EODHD          |  Feature       | ----> value/quality/growth (25)
   fundamentals > |  Pipeline      |
                  +-------+--------+
                          |
                          v
                +---------+----------+
                |  Purged K-fold CV  |
                |  (Lopez de Prado)  |
                +---------+----------+
                          |
              +-----------+-----------+
              |                       |
              v                       v
       +-------------+        +---------------+
       |  LightGBM   |        |  Transformer  |
       |  LambdaRank |        |  (listwise)   |
       +------+------+        +-------+-------+
              \                       /
               +---------+-----------+
                         |
                         v
                +--------+---------+
                |  CVXPY long-short |
                |  dollar/sector/   |
                |  beta neutral     |
                +--------+----------+
                         |
                         v
                +--------+----------+
                |  Backtest +       |
                |  Tearsheet        |
                +-------------------+
```

## Bias corrections

| Bias               | Mitigation                                                                          |
|--------------------|-------------------------------------------------------------------------------------|
| Look-ahead         | Fundamentals usable the day after the report date (else ``period_end + 90d``)        |
| Survivorship       | Point-in-time universe; delisted names kept, with a -30% delisting return            |
| Snooping           | ``PurgedKFold`` with embargo (Lopez de Prado, AFML)                                  |
| Cross-sectional    | Per-date z-score + sector-neutralisation + cross-sectional excess returns as labels  |
| Multiple testing   | Benjamini-Hochberg FDR-adjusted IC t-stats for factor selection                      |
| Transaction cost   | Fixed bps + Corwin-Schultz spread + Almgren sqrt-impact                               |

## Repo layout

```
src/csfm/
  data/         ingestion + storage
  factors/      ~70 alpha factors and the neutralisation pipeline
  ml/           purged CV, LightGBM, TFT, ensemble
  portfolio/    CVXPY optimiser, cost model, backtest engine
  eval/         IC, decile spreads, factor exposure, reports
notebooks/      EDA + factor zoo + IC + training + backtest report
tests/          unit tests (factor formulas, leakage, optimiser feasibility)
conf/           YAML config
```

## Honest expectations

The original paper's headline 20% / Sharpe>2 numbers leveraged short-interest,
analyst-revision, and likely options data. With our free-data factor set, a
realistic post-cost target on the 2021-2025 OOS window is **Sharpe 0.8-1.3**
with ~100% annual turnover. The pedagogical value is rigorous CV, bias
handling, portfolio construction, and ML for ranking. See [STRETCH.md](STRETCH.md)
for paid/scraped sources that can push toward the paper's numbers.

## License

MIT.
