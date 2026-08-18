# Changelog

All notable project changes are documented here.

## Unreleased

### Added

- Added an optional, local-only yfinance Yahoo acquisition connector and `pfl fetch` command.
- Added a closed `pfl-data/0.1.0` audit/export contract with explicit identity, currency, basis,
  coverage, corporate-action evidence, request provenance, and analytical ineligibility.
- Added the local-first `analyze`, `replay`, `stress`, and `validate` Python API.
- Added strict CSV/JSON portfolio, history, FX, and shock inputs with a zero-dependency `pfl` CLI.
- Added immutable `pfl-result/0.1.0` results and strict deterministic JSON output.
- Added three offline examples, two notebooks, bundled synthetic data, and product-surface tests.
- Initial OSS documentation boundary and Python-oriented repository hygiene.
- Added the MIT license for the first public OSS release.
- Frozen product, methodology, and architecture contracts for v0.1.
- Established `pfl-methodology/0.1.0`, `pfl-scenario-registry/0.1.0`, and `pfl-conformance-fixture-schema/0.1.0` identifiers.
- Added the canonical language-neutral conformance contract and accepted test vectors.

### Changed

- Defined the intentional package-root export surface and documented local workflows.
- Replaced bootstrap placeholders with frozen v0.1 boundaries for first insight, historical replay, hypothetical stress, unavailable results, reporting currency, proxy consent, privacy, and cross-language conformance.

### Not included

- Centralized/public-server market data, analytical Yahoo-basis authorization, website changes,
  broker connections, and production default hypothetical magnitudes remain outside v0.1.
