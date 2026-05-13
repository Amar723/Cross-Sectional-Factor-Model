# Cross-Sectional Factor Model

A long-short, dollar-neutral, sector & beta-neutral cross-sectional stock ranker.
~70 alpha factors -> LightGBM (LambdaRank) + Temporal Fusion Transformer ->
CVXPY portfolio optimisation -> backtest.

## Why this project

Reproduces the rigorous-bias-correction style of recent ML cross-sectional
ranking papers (purged CV, point-in-time data, sector/beta neutralisation,
realistic transaction costs) on free data only:

- **yfinance** for survivorship-bias-aware OHLCV across the Russell 3000.
- **Alpha Vantage free tier** (25 req/day) for fundamentals, news sentiment,
  and insider transactions on a curated 200-300 name subset (top by ADV).

See [conf/config.yaml](conf/config.yaml) for the full hyperparameter surface.

## Quick start

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install

# 2. set your free Alpha Vantage key
export ALPHAVANTAGE_API_KEY=YOUR_KEY_HERE

# 3. one-time bootstrap (will run incrementally as the AV budget allows)
csfm ingest universe
csfm ingest prices                     # full Russell 3000 from yfinance, fast
csfm ingest fundamentals --n-calls 20  # uses 20 of your daily 25 AV calls
csfm ingest news --n-calls 3
csfm ingest insider --n-calls 2

# 4. build factors and train
csfm features build
csfm train lgbm --optuna

# 5. backtest and report
csfm backtest --optimizer cvxpy
csfm report
```

## Architecture

```
                  +----------------+
   yfinance ----> |                | ----> price/momentum/risk/liquidity (34)
                  |  Universe +    |
   Alpha Vantage  |  Feature       | ----> value/quality/growth (25, subset)
   (cached)  ---> |  Pipeline      |
                  |                | ----> news + insider (11, subset)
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
| Look-ahead         | Fundamentals lagged ``period_end + 90d`` via DuckDB as-of join                       |
| Survivorship       | Point-in-time universe + delisted tickers retained with terminal returns             |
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
