# Portfolio Fragility Lab

[![CI](https://github.com/luiguiHerrera/portfolio-fragility-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/luiguiHerrera/portfolio-fragility-lab/actions/workflows/ci.yml)

Portfolio Fragility Lab (PFL) is a local-first Python tool for examining where a portfolio is concentrated, dependent, or fragile beyond what headline weights, return, and volatility show.

It answers a small set of explicit questions:

- How concentrated is capital?
- Which assets behave as a cluster instead of independent exposures?
- How much of portfolio risk is carried by each position?
- What happened to the supplied assets during selected historical stress windows?
- What happens under explicit user-defined shocks?

PFL does not optimize portfolios, predict returns, or turn these results into buy/sell signals. Historical replay and hypothetical stress remain separate, and assumptions stay visible.

The core package is deterministic, has no runtime dependencies, reads files you supply, and has no broker connection, API keys, or hidden downloads. An explicitly invoked optional Yahoo connector can acquire public history on the user's computer. It requires Python 3.11 or newer.

## Install

From a checkout:

```bash
python -m pip install .
```

## First CLI analysis

List the installed offline example files:

```bash
pfl examples
```

Then use the displayed paths:

```bash
pfl analyze /path/to/portfolio.csv \
  --history /path/to/history.csv \
  --reporting-currency USD
```

Strict machine-readable output is available on every calculation command:

```bash
pfl analyze portfolio.csv --history history.csv \
  --reporting-currency USD --format json
```

Other offline commands are:

```bash
pfl validate portfolio.csv --history history.csv --reporting-currency USD
pfl replay portfolio.csv --history history.csv \
  --episode COVID_CRASH --reporting-currency USD
pfl stress portfolio.csv --shocks stress.json --reporting-currency USD
```

CLI exit codes are stable across human and JSON output:

- `0`: successful request with a top-level `OK` result;
- `1`: completed request with a top-level `UNAVAILABLE` or other non-`OK` analytical result;
- `2`: typed parsing, input, or CLI request failure.

Commands never modify the supplied files.

## First Python analysis

The common path accepts an asset-to-weight mapping. History is optional; without it, concentration remains available and market-data sections report why they are unavailable.

```python
from portfolio_fragility import analyze

result = analyze(
    {"GLOBAL_EQ": 60, "TECH_EQ": 25, "BONDS": 15},
    reporting_currency="USD",
)

print(result.concentration["effective_holdings"])
payload = result.to_dict()  # newly allocated, safe for downstream composition
```

With local history:

```python
result = analyze(
    "portfolio.csv",
    history="history.csv",
    reporting_currency="USD",
)

print(result.risk["portfolio_volatility"])
print(result.clusters["clusters"])
print(result.to_json())
```

Intentional root exports include `analyze`, `replay`, `stress`, `validate`, `AnalysisResult`,
`PortfolioInputError`, plus the optional acquisition contracts described below.

## Optional local Yahoo acquisition

Core PFL remains dependency-free and offline. A local user can opt into Yahoo history acquisition:

```bash
python -m pip install 'portfolio-fragility[yahoo]'
pfl fetch AAPL SPY GLD --provider yahoo \
  --start 2020-01-01 --end 2024-12-31 \
  --output portfolio.pfl-data.json --format json
```

Python callers can use `fetch_history(...)`, `YahooSource`, `make_bundle(...)`, and
`export_bundle(...)`. Fetching accepts exact symbols and date ranges; it never accepts or transmits
portfolio weights.

The `pfl-data/0.1.0` export preserves top-level `operation`/`status`, verified provider symbol,
Yahoo exchange label, asset class,
currency, exact yfinance request flags, actual coverage, both `Close` and `Adj Close` evidence,
dividends, splits, timezone/date normalization, and a digest of the deterministic `data` payload.
The separate `generated_at` field is nondeterministic. Existing files are never overwritten.

Yahoo adjusted history is classified only as `ADJUSTED_PRICE`; raw `Close` is classified only as
`PRICE_ONLY`. Neither is silently promoted to PFL `TOTAL_RETURN`, and both are exported as
analytically ineligible under the frozen v0.1 methodology. A separately reviewed transformation is
required before these values may feed `analyze` or `replay`.

Identity fails closed unless Yahoo returns a matching symbol, exchange/market, asset class, and
ISO-4217 currency. `VUAA` specifically requires an explicit listing such as `VUAA.L` or `VUAA.MI`.
The canonical identifier is Yahoo-scoped and includes Yahoo's exchange label; it is not asserted to
be a MIC or a cross-provider security-master identifier.

This connector runs only on the user's computer. Yahoo and network intermediaries can observe the
public IP, request timing, symbols, date range, interval/options, user agent, and transport/session
metadata; they do not receive weights, reporting currency, portfolio values, PFL results, or output
paths. yfinance can keep cookie/timezone caches on the local computer. Yahoo data rights and terms
remain the user's responsibility; yfinance describes its Yahoo access as intended for personal,
research, and educational use.

Important qualification limitation: yfinance sorts and de-duplicates upstream rows before returning
its DataFrame. PFL rejects duplicates and unsorted dates exposed by that returned frame, but cannot
attest to Yahoo wire-raw ordering or duplicates. `keepna=True` is used so exposed incomplete rows fail
closed instead of being dropped. Importing PFL never imports yfinance; it is loaded only when the
Yahoo connector is invoked.

## Local file contract

`portfolio.csv` requires exact `asset` and `weight` columns. Optional columns are `currency`, `return_basis`, and `bucket`.

```csv
asset,weight,currency,return_basis,bucket
ALPHA,60,USD,TOTAL_RETURN,BROAD_EQ
BETA,40,USD,TOTAL_RETURN,DEFENSIVE_EQ
```

`history.csv` requires explicit identity and metadata on every row:

```csv
asset,date,value,currency,return_basis,source,provenance,inception_date,as_of
ALPHA,2024-01-02,100.0,USD,TOTAL_RETURN,LOCAL_EXPORT,adjusted-values-v1,2010-01-01,2024-12-31
```

JSON accepts the same record fields. Portfolio JSON may also be an asset-to-weight object or `{"reporting_currency":"USD","holdings":[...]}`. FX input requires `reporting_currency`, `local_currency`, `date`, `value`, and `provenance`. PFL rejects unknown/ambiguous columns, conflicting metadata, identity mismatches, unadjusted prices, missing FX, and price-only history without explicit opt-in.

Pandas is not a dependency and DataFrames are not accepted directly in v0.1. Convert explicitly with `df.to_dict(orient="records")`; the resulting records pass through the same validation boundary.

## Results and interpretation

`AnalysisResult` is an immutable strict-JSON snapshot using schema `pfl-result/0.1.0`. It exposes `portfolio`, `concentration`, `risk`, `clusters`, `drawdown`, `replay`, `stress`, `counterfactuals`, and `availability`. JSON uses stable key ordering, ISO dates, explicit statuses and reason codes, and forbids NaN/Infinity.

Historical replay and hypothetical stress are deliberately separate:

- Historical replay uses supplied observed values in a frozen registry window and does not claim the user held the assets then.
- Hypothetical stress applies visible user-supplied shocks with no historical dates, probability, calibration claim, or recovery estimate.

Behaviour clusters describe sample co-movement. They are not causal factors, proven risk sources, or forecasts.

## Examples and notebooks

- `examples/getting_started.py`
- `examples/hidden_cluster.py`
- `examples/replay_stress_and_composition.py`
- `notebooks/getting-started.ipynb`
- `notebooks/historical-stress.ipynb`

All use bundled deterministic synthetic data and public API imports only.

## Contracts and development

- [Product contract](docs/PRODUCT.md)
- [Quantitative methodology](docs/METHODOLOGY.md)
- [Architecture contract](docs/ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [MIT license](LICENSE)
- [Canonical conformance contract](fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json)

Run the tests and frozen conformance cases:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m portfolio_fragility.conformance \
  fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json
```

Frozen identifiers are `pfl-methodology/0.1.0`, `pfl-scenario-registry/0.1.0`, and `pfl-conformance-fixture-schema/0.1.0`.
