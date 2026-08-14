# Architecture contract

**Architecture version:** `pfl-architecture/0.1.0`

## Authority flow

```text
Canonical contracts and frozen fixtures (this repository)
                         |
                         v
Future Python quantitative reference
                         |
                         v
Language-neutral conformance run
                         |
                         v
Existing bilingual Luiguiherrera website implementation
```

This repository owns quantitative semantics, version registries, typed result shapes, deterministic ordering/tolerances, and accepted conformance vectors. The future Python implementation proposes expected outputs; independent formula review freezes them. Every implementation consumes the same frozen JSON and must not regenerate its own expectations.

The existing website remains a separate consumer. Website routing, presentation, bilingual copy, and deployment stay in its canonical repository. This repository does not authorize website mutation.

## Engine boundary

The future engine accepts validated portfolio input, an explicit reporting currency, versioned methodology/scenario identifiers, market/FX series with provenance, and session-scoped proxy or price-only consent. It returns structured available or `UNAVAILABLE` results plus assumptions, coverage, dates, units, return basis, currency, quality flags, and proxy metadata.

The engine owns formulas, status propagation, cluster membership/order, and first-insight facts. A UI may translate approved labels but must not independently rank findings, infer proxies or currency, alter scenario vectors, calculate substitute values, or blend historical and hypothetical results.

## Data and privacy boundaries

Production market-data and FX integration is `NOT_AUTHORIZED_YET`. A future adapter needs a separately approved source/licensing, corporate-action, point-in-time, calendar, freshness, identifier, FX, error, and provenance contract before it can claim conformance.

No adapter may silently splice vendors, indices, predecessor instruments, or share classes. Required FX converts source values into the explicit reporting currency before returns are calculated. Missing FX produces `UNAVAILABLE/FX_UNAVAILABLE`.

Portfolio state and consent are session-local/private by default. Historical proxy consent is per asset, episode, and mapping and expires with the session; changed holdings invalidate the relevant consent. Telemetry may contain only controlled operational fields and must exclude portfolio composition, values, pasted input, calculated results, consent detail, and stable identity.

## Contract and version boundaries

- `pfl-methodology/0.1.0` versions formulas, constants, status propagation, and numerical semantics.
- `pfl-scenario-registry/0.1.0` versions observed replay windows plus hypothetical scenario IDs, bucket taxonomy, and machinery. Named historical dates are registry windows, not universal event boundaries.
- `pfl-conformance-fixture-schema/0.1.0` versions the language-neutral fixture shape.

The canonical contract is [../fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json](../fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json). Schema or quantitative behavior changes require semantic version review; changing frozen expected values is never a formatting change.

## Current implementation state

No quantitative engine, package API, UI, persistence layer, or production data adapter exists. Their implementation is outside this freeze.
