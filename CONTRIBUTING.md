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

Product and engine changes must pass:

```text
git diff --check
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m portfolio_fragility.conformance fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json
python -m build --no-isolation
isolated wheel install and installed `pfl`/Python smoke checks
strict JSON parsing for fixtures, notebooks, and representative CLI results
```

New runtime dependencies require justification and review. Keep examples deterministic and offline, notebooks limited to the permanent set, and public root exports intentional. An OSS license still requires separate owner authorization.
