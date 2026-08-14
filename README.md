# Portfolio Fragility Lab

Portfolio Fragility Lab (PFL) is a public open-source project for examining portfolio fragility. This repository will contain the Python quantitative reference implementation and language-neutral conformance fixtures for the existing Luiguiherrera website module.

The project is in bootstrap state: no analytics engine, package, or user interface has been implemented.

## Product guardrails

- Educational analysis only: no trade recommendations or market predictions.
- Portfolio data is private by default.
- Historical replay and hypothetical stress are distinct concepts.
- Historical proxies must never be introduced silently.
- The first non-trivial user insight must be available within 60 seconds, with a 20–30 second target.

## Documentation

- [Product boundary](docs/PRODUCT.md)
- [Methodology boundary](docs/METHODOLOGY.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

Development tooling and a license will be selected before the first implementation and public release.
