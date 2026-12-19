"""daid - Day-Ahead / IntraDay spread analysis.

Pipeline behind the MSc thesis "Renewable Forecast Errors and the
Day-Ahead / Intraday Spread: Information Flow and Market Efficiency in the
German and Danish Power Markets" (P.-L. Roseau, ESCP Business School).

Modules
-------
config          sample, zones, cost assumptions, pre-specified backtest variants
timeutils       UTC / CET-CEST handling, delivery days, gate closures
vintage         vintage-stamped storage of forecasts and look-ahead guards
ingest_entsoe   ENTSO-E Transparency Platform ingestion (needs an API token)
ingest_prices   loaders for exchange intraday index files (EPEX SPOT, Nord Pool)
simulate        simulated placeholder panel with a documented data-generating process
panel           construction of the hourly analysis panel
models          OLS/Newey-West, quantile regression, asymmetry, breaks, volatility
backtest        walk-forward trading tests with explicit costs and limits
analysis        runs every specification reported in the thesis
report          LaTeX tables, figures and in-text numbers
"""

__version__ = "0.2.0"
