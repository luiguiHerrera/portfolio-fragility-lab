# Portfolio Fragility Lab

Portfolio Fragility Lab (PFL) is an educational, open-source tool for exposing concentration and diversification illusion in a submitted portfolio. It separates observed historical behaviour from constructed hypothetical stress and reports unavailable results instead of fabricating coverage.

This repository contains the normative Python quantitative reference and the canonical language-neutral conformance contract. It has no user interface, network layer, or production market-data integration.

## Frozen v0.1 contracts

- Methodology: `pfl-methodology/0.1.0`
- Scenario registry: `pfl-scenario-registry/0.1.0`
- Fixture schema: `pfl-conformance-fixture-schema/0.1.0`
- Contract: [fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json](fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json)

The first market-data insight, when clustering is available, is: `N` holdings map to `K` observable historical-behaviour clusters, together with the largest cluster's capital share. Clusters describe co-movement in a documented sample; they are not causal factors or proven sources of risk. Deterministic capital concentration is the fallback.

## Guardrails

- Educational analysis only; no recommendations, forecasts, optimization, or universal fragility score.
- Portfolio data is private by default, and telemetry excludes portfolio composition and results.
- Reporting currency is an explicit engine input; FX is never assumed silently.
- Historical proxies require visible, asset-and-episode-specific consent that lasts only for the current session.
- Historical replay defaults to a consistent documented total-return basis. Price-only approximation requires explicit opt-in and a visible limitation; otherwise it is `UNAVAILABLE_PRICE_ONLY`.
- Historical windows are versioned registry windows, not universal definitions of when a crisis began or ended.
- Hypothetical scenario machinery and taxonomy are frozen; production default magnitudes are not. Fixture vectors exist only to test conformance.

## Documentation

- [Product contract](docs/PRODUCT.md)
- [Methodology contract](docs/METHODOLOGY.md)
- [Architecture contract](docs/ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Reference engine

Python 3.11 or newer is required. The package has no runtime dependencies.

Run the deterministic tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Run the frozen canonical conformance cases:

```bash
PYTHONPATH=src python -m portfolio_fragility.conformance \
  fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json
```

The engine accepts supplied provider-independent series only. Conformance shock vectors are test vectors, not production presets.

An OSS license remains unfrozen. No license is granted by this repository until the owner explicitly adds one.
