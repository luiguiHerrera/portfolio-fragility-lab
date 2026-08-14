# Contributing

Keep changes small, scoped, deterministic, and reviewable.

## Contract discipline

- Treat `docs/METHODOLOGY.md` and the canonical fixture contract as normative.
- Do not change accepted formulas, constants, registry windows, status propagation, ordering, tolerances, or expected values without an explicit methodology/version review.
- Keep observed historical replay separate from constructed hypothetical stress.
- Do not describe historical-behaviour clusters as causal factors or proven risk sources.
- Never add silent FX assumptions, proxies, price-only approximations, asset exclusions, or weight renormalization after missing data.
- Keep proxy and price-only consent explicit, visible, specific, and session-scoped.
- Do not treat fixture scenario vectors as forecasts, recommendations, calibrated shocks, or production defaults.
- Do not commit real portfolio data, credentials, generated environments, or unrelated files.

## Conformance changes

Quantitative behavior requires Python reference tests and language-neutral fixtures. Fixture IDs, ordering, dates, statuses, booleans, and cluster membership compare exactly; numeric values use the documented tolerances. Python may generate proposed expected values, but independent formula review must approve them before freezing. Other languages consume, rather than regenerate, those values.

Use semantic versioning:

- patch: clarification or additive fixture without changed valid behavior;
- minor: backward-compatible optional calculation/output;
- major: breaking schema or changed existing semantics.

Any expected-number change requires fixture review and a methodology-version assessment.

## Validation

Documentation-only contract changes must pass:

```text
git diff --check
JSON parsing for every tracked fixture/contract
documentation-link/reference checks
repository integrity checks
review confirming that no implementation or production-data integration was added
```

Project tooling and an OSS license require separate owner authorization.
