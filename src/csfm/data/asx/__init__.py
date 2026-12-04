"""ASX data layer: source adapters, report-date fundamentals, point-in-time universe.

Modules
-------
``schema``        canonical column names and symbol normalisation
``eodhd``         EODHD HTTP client and pure JSON parsers
``files``         vendor-neutral CSV importers (Norgate / SIRCA / DatAnalysis exports)
``fundamentals``  report-date stamping, half-year derivation, repo-schema writer
``universe``      point-in-time "outside the ASX 100" eligibility with liquidity floors
``audit``         history, survivorship, delisting spot check, report-date coverage
"""
