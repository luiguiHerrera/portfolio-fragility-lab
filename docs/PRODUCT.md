# Product contract

**Contract version:** `pfl-product/0.1.0`

**Methodology:** `pfl-methodology/0.1.0`

## Purpose and user value

PFL helps a user discover one defensible portfolio fragility that position count or allocation labels can hide. It is educational analysis, not personalized advice, a forecast, or a recommendation.

The local Python product provides a visible first insight without login, broker connection, API key, absolute portfolio value, remote service, or methodology choices.

## Input contract

The minimum input is a static, long-only list of stable instrument identifiers and non-negative relative weights. At least one weight must be positive. The supported entry paths are:

1. a Python asset-to-weight mapping or structured list of records;
2. a strict local CSV file;
3. a strict local JSON file; and
4. bundled deterministic examples and notebooks.

Weights are never silently omitted or made equal. Non-unit totals are normalized with a visible notice. Identity, currency, cash, and proxies are never guessed. Reporting currency is an explicit input before any return-derived analysis. History rows explicitly declare `asset`, `date`, `value`, `currency`, `return_basis`, `source`, and `provenance`.

Shorts, derivatives, leverage, liabilities, ambiguous CSV column mapping, account data, cost basis, tax, goals, horizon, optimization, broker connectivity, live data, and DataFrame-native ingestion are outside v0.1.

## Public product surfaces

The primary interface is the root Python API: `analyze`, `replay`, `stress`, and `validate`. Each returns an immutable `AnalysisResult` with strict JSON serialization. The `pfl` CLI offers equivalent operations plus bundled-example discovery; JSON requests are semantically equivalent to the corresponding Python calls.

The result schema `pfl-result/0.1.0` exposes stable portfolio, concentration, risk, clusters, drawdown, replay, stress, counterfactuals, and availability sections. A section that was not requested or lacks data remains explicit rather than disappearing.

## First-insight contract

When comparable history supports clustering, the first insight reports:

> `N` holdings → `K` observable historical-behaviour clusters; largest cluster = `X%` of supplied capital.

It also shows members, included/excluded holdings, capital coverage, observation dates and count, return basis, reporting currency, and any approved proxy. It must say that similarity is sample-dependent and does not prove shared holdings, causality, a permanent relationship, or a future outcome.

If clustering is unavailable, the first insight is deterministic capital concentration from supplied weights: largest holding share, HHI, and effective holding count. No cluster is forced and no missing holding is silently excluded or renormalized away.

## Analysis contract

After the first insight, PFL may expose:

- capital concentration;
- trailing historical volatility, covariance, correlation, contribution to volatility, and volatility diversification ratio;
- historical-behaviour clusters;
- static-share wealth, drawdown, recovery, and underwater periods;
- replay across named observed registry windows;
- explicit one-step hypothetical stress; and
- remove/change-one-holding counterfactuals.

Historical replay and hypothetical stress are different result types and must remain visually and semantically distinct:

- **Historical replay** uses observed adjusted values over an exact versioned registry window. The window is a maintained analytical convention, not a universal crisis boundary or a forecast.
- **Hypothetical stress** applies visible constructed assumptions with no dates, likelihood, historical claim, or recovery estimate. Production default magnitudes are not frozen in v0.1.

## Unavailable, proxy, and privacy rules

`UNAVAILABLE` is a typed, visible result with a stable reason, affected assets, requirement, and observed state. It is never zero, blank output, or silent omission. Valid weight-only results remain available when market-data results do not.

Historical proxies are off by default. Consent must identify the asset, episode, proxy, source, rationale, affected dates/analyses, and limitation. Consent is specific to that mapping and current session; changing the holding or starting a new session invalidates it. Proxy use remains visible everywhere it affects a result.

Default replay requires a consistent documented total-return basis. When only price data is available, replay is `UNAVAILABLE_PRICE_ONLY`. An explicit price-only approximation opt-in may enable a result carrying `PRICE_RETURN_ONLY` (and `MIXED_RETURN_BASIS` when applicable) beside a visible distributions-omitted limitation.

Portfolio composition, weights, values, pasted text, results, and stable user identity must not enter product analytics. Runtime storage is session-local/private by default unless a later contract explicitly changes it.

## Prohibited claims

PFL must not label a portfolio safe, optimized, resilient, suitable, or appropriately diversified; prescribe a trade; assign scenario probabilities; call clusters causal factors or proven risk sources; equate volatility with total risk; present fixture shock vectors as forecasts, recommendations, or production defaults; or imply that a historical window will repeat.
