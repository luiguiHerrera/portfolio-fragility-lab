# Product contract

**Contract version:** `pfl-product/0.1.0`

**Methodology:** `pfl-methodology/0.1.0`

## Purpose and user value

PFL helps a user discover one defensible portfolio fragility that position count or allocation labels can hide. It is educational analysis, not personalized advice, a forecast, or a recommendation.

The successful path provides a visible first insight within 60 seconds, targeting 20–30 seconds, without login, broker connection, API key, absolute portfolio value, or methodology choices.

## Input contract

The minimum input is a static, long-only list of stable instrument identifiers and non-negative relative weights. At least one weight must be positive. The entry paths are:

1. one-click approved synthetic example;
2. forgiving ticker-and-weight paste with inline review; and
3. editable manual rows as fallback.

Omitted weights may be treated as equal only after an explicit user choice. Non-unit totals may be normalized only with a visible notice. Identity, currency, cash, and proxies are never guessed. Reporting currency is an explicit engine input before any return-derived analysis.

Shorts, derivatives, leverage, liabilities, CSV mapping, account data, cost basis, tax, goals, horizon, optimization, and broker connectivity are outside v0.1.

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
