# Architecture contract

**Architecture version:** `pfl-architecture/0.1.0`

## Authority flow

```text
Canonical contracts and frozen fixtures (this repository)
                         |
                         v
Python quantitative reference package
                         |
                         v
Local product surface (Python API, CLI, CSV/JSON, notebooks)
                         |
                         v
Language-neutral conformance run
                         |
                         v
Existing bilingual Luiguiherrera website implementation
```

This repository owns quantitative semantics, version registries, typed result shapes, deterministic ordering/tolerances, the Python reference implementation, and accepted conformance vectors. Every implementation consumes the same frozen JSON and must not regenerate its own expectations.

The existing website remains a separate consumer. Website routing, presentation, bilingual copy, and deployment stay in its canonical repository. This repository does not authorize website mutation.

## Engine boundary

The engine accepts validated portfolio input, an explicit reporting currency, versioned methodology/scenario identifiers, supplied market/FX series with provenance, and session-scoped proxy or price-only consent. It returns structured available or `UNAVAILABLE` results plus assumptions, coverage, dates, units, return basis, currency, quality flags, and proxy metadata.

The engine owns formulas, status propagation, cluster membership/order, and first-insight facts. A UI may translate approved labels but must not independently rank findings, infer proxies or currency, alter scenario vectors, calculate substitute values, or blend historical and hypothetical results.

## Local product boundary

`inputs.py` snapshots strict local CSV, JSON, and plain Python records into the accepted exact engine value types. Unsupported columns and inconsistent identity, currency, basis, source, or provenance fail before calculation. DataFrames are converted by callers to plain records; pandas is not a dependency.

`api.py` orchestrates only existing normative kernels. It does not retain caller-owned identity-bearing objects or introduce substitute formulas. `AnalysisResult` stores a canonical strict-JSON snapshot and returns a new allocation from every property, preventing post-boundary caller mutation. `cli.py` formats the same public results and has no network or persistence behavior.

## Data and privacy boundaries

Centralized or public-server market-data and FX integration is `NOT_AUTHORIZED_YET`. The optional
Yahoo connector is a local-user acquisition adapter, not part of the quantitative engine and not a
conforming analytical data source. It emits the separate `pfl-data/0.1.0` audit envelope and leaves
its Yahoo `ADJUSTED_PRICE` or `PRICE_ONLY` values analytically unavailable. A future analytical
adapter still needs separately approved source/licensing, corporate-action, point-in-time, calendar,
freshness, identifier, FX, error, and provenance semantics before it can claim conformance.

No adapter may silently splice vendors, indices, predecessor instruments, or share classes. Required FX converts source values into the explicit reporting currency before returns are calculated. Missing FX produces `UNAVAILABLE/FX_UNAVAILABLE`.

Portfolio state and consent are session-local/private by default. Historical proxy consent is per asset, episode, and mapping and expires with the session; changed holdings invalidate the relevant consent. Telemetry may contain only controlled operational fields and must exclude portfolio composition, values, pasted input, calculated results, consent detail, and stable identity.

## Contract and version boundaries

- `pfl-methodology/0.1.0` versions formulas, constants, status propagation, and numerical semantics.
- `pfl-scenario-registry/0.1.0` versions observed replay windows plus hypothetical scenario IDs, bucket taxonomy, and machinery. Named historical dates are registry windows, not universal event boundaries.
- `pfl-conformance-fixture-schema/0.1.0` versions the language-neutral fixture shape.

The canonical contract is [../fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json](../fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json). Schema or quantitative behavior changes require semantic version review; changing frozen expected values is never a formatting change.

## Current implementation state

The importable package under `src/portfolio_fragility` implements deterministic validation, alignment, concentration, sample statistics, portfolio risk, observable-behaviour clustering, static-share paths, drawdown, supplied-series historical replay, hypothetical stress machinery, counterfactuals, canonical conformance execution, strict local loaders, the public orchestration API, and the `pfl` CLI.

There is no GUI, web server, remote PFL persistence layer, centralized data service, public proxy, or
production analytical data adapter. Network code exists only behind the explicitly invoked optional
local Yahoo connector. The existing website remains a separate conformance consumer.
