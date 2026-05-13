# Stretch goals — pluggable paid/scraped data sources

Each adapter lands in `src/csfm/data/` next to the existing yfinance + Alpha
Vantage adapters and emits the factor-pipeline schema (`date`, `symbol`, value
columns). Wire them into `factors/sentiment.py` or `factors/fundamental.py`.

| Source                  | Frequency      | Free?                | Adapter target                              | Factors enabled                   |
|-------------------------|----------------|----------------------|---------------------------------------------|------------------------------------|
| FINRA short interest    | Bi-monthly     | Yes (csv download)   | `data/finra_short_interest.py`              | days-to-cover, short utilisation   |
| SEC EDGAR 13F-HR        | Quarterly      | Yes (full-text scrape)| `data/edgar_13f.py`                         | hedge-fund crowding, 13F sentiment |
| IBES / Refinitiv I/B/E/S| Daily          | No                   | `data/ibes.py`                              | EPS revisions, recommendations     |
| Estimize                | Daily          | Paid                 | `data/estimize.py`                          | crowd-sourced earnings dispersion  |
| Quandl/Sharadar SF1     | Quarterly      | Paid                 | `data/sharadar.py`                          | richer fundamentals, point-in-time |
| Polygon.io              | Tick / minute  | Freemium             | `data/polygon.py`                           | true VWAP, microstructure imbalance|
| RavenPack               | Real-time      | Paid                 | `data/ravenpack.py`                         | event-time news factors            |
| Alpha Vantage Premium   | -              | Paid                 | flip throttle in `conf/config.yaml`          | options, more news, real-time     |

## Roadmap items

1. Per-name borrow-cost surface for the short leg (currently a flat 50 bps).
2. Intraday rebalancing simulator (today: end-of-day weekly).
3. Risk model integration (Barra-style) for ex-ante factor exposure caps.
4. Live paper-trading via Alpaca/IBKR using the same `csfm` CLI.
