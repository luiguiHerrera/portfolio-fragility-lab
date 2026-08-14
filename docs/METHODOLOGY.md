# Quantitative methodology

**Methodology identifier:** `pfl-methodology/0.1.0`

**Scenario registry:** `pfl-scenario-registry/0.1.0`

**Fixture schema:** `pfl-conformance-fixture-schema/0.1.0`

**Reference arithmetic:** IEEE-754 binary64

This document is normative for v0.1. The companion [conformance contract](../fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json) freezes language-neutral shapes, ordering, tolerances, and accepted test vectors.

The local Python API and CLI are orchestration surfaces over this unchanged engine. Local CSV/JSON parsing, result schema `pfl-result/0.1.0`, human formatting, and notebook examples do not change formulas, windows, status propagation, tolerances, or frozen expected values. All return-derived calculations still enter through the canonical identity, basis, currency, provenance, and complete-case alignment boundary described below.

## 1. Portfolio, weights, currency, and returns

v0.1 supports a static, long-only portfolio. Each holding has a stable `asset_id` and a finite raw weight `a_i >= 0`; at least one weight must be positive. Zero-weight rows remain available for diagnostics but are excluded from calculations. Shorts, derivatives, leverage, and liabilities are `UNAVAILABLE/UNSUPPORTED_PORTFOLIO`. Cash exists only when explicitly supplied as a holding.

Normalize in ascending `asset_id` order with compensated summation:

```text
w_i = a_i / sum_j(a_j)
```

The normalized sum must equal one within `1e-12`. Only the lexicographically last positive weight may absorb a residual of magnitude `<= 1e-12`; larger residuals are errors. A raw total differing from one by more than `1e-12` requires a visible normalization notice.

`reporting_currency` is a required engine input expressed as an ISO-4217 code. There is no implicit default. Convert each local adjusted value before calculating returns:

```text
reporting_value_i,t = local_value_i,t
                      * FX(reporting-currency units per local-currency unit)_t
```

Missing required FX makes the affected result `UNAVAILABLE/FX_UNAVAILABLE`. Conversion is not a proxy, and PFL assumes no currency hedge unless the instrument itself embodies one.

Default historical replay requires a consistent, documented adjusted total-return basis. Values must reflect distributions and splits. Raw unadjusted close is rejected as `UNAVAILABLE/UNADJUSTED_PRICE`.

If only split-adjusted price data is available, the default result is `UNAVAILABLE_PRICE_ONLY`. A price-only approximation is allowed only after explicit user opt-in for the affected analysis and must carry `PRICE_RETURN_ONLY`, identify affected assets, and visibly state that distributions are omitted. A mixed-basis approximation also carries `MIXED_RETURN_BASIS` and is never described as total return. Price-only consent is not proxy consent.

For aligned adjusted values `P_i,t > 0`, use simple arithmetic returns:

```text
r_i,t = P_i,t / P_i,t-1 - 1
```

Log returns are not used.

## 2. Alignment, coverage, and availability

- Sort canonical dates ascending and reject conflicting duplicate `(asset_id, date)` observations.
- Convert to reporting currency first.
- Use one complete-case set of valuation dates across all positive-weight assets for multivariate calculations.
- Never forward-fill values, FX, or returns; pairwise deletion is prohibited.
- Returns are between consecutive complete-case valuations. A gap over seven calendar days is excluded from trailing risk estimation and makes replay `UNAVAILABLE/GAPPED_SERIES`.
- Never exclude a missing positive-weight holding and renormalize the remainder for an aggregate result.

Minimums are:

| Calculation | Minimum | v0.1 default |
|---|---:|---:|
| Weight normalization and concentration | one positive holding | current input |
| Static path return | two aligned values | selected window |
| Drawdown/timing | three aligned values | selected window |
| Volatility/covariance/correlation/risk contribution | 60 aligned returns | latest 252 daily returns |
| Behaviour clustering | three positive-weight assets and 60 aligned returns | latest 252 daily returns |
| Diagnostic 60-return rolling correlation | 120 aligned returns | latest 252 daily returns |
| Historical replay | boundary coverage, three values, no gap over seven days | registry window |

Samples of 60–251 aligned returns carry `LOW_SAMPLE`. Rolling correlation is diagnostic only and does not determine clusters.

`UNAVAILABLE` is a typed object containing `status`, stable `reason_code`, visible `message`, `affected_asset_ids`, `required`, and `observed`. It is not numeric zero, bare null, empty text, or silent omission. Core reasons are frozen in the conformance contract and include `ASSET_NOT_EXIST`, `INSUFFICIENT_OBSERVATIONS`, `MISSING_EPISODE_COVERAGE`, `FX_UNAVAILABLE`, `UNADJUSTED_PRICE`, `UNAVAILABLE_PRICE_ONLY`, `GAPPED_SERIES`, `ZERO_PORTFOLIO_VOLATILITY`, `INSUFFICIENT_HOLDINGS`, `DEGENERATE_CORRELATION`, `UNSUPPORTED_PORTFOLIO`, `INVALID_COUNTERFACTUAL`, and `INVALID_INPUT`.

## 3. Concentration and trailing historical risk

Capital concentration is deterministic:

```text
HHI = sum_i(w_i^2)
effective_holdings = 1 / HHI
```

Effective holdings measures weight concentration, not independent risk bets.

For `T >= 60` aligned daily returns, use sample estimates with the `T-1` denominator:

```text
mean_i = sum_t(r_i,t) / T
Cov_daily(i,j) = sum_t[(r_i,t-mean_i)(r_j,t-mean_j)] / (T-1)
Sigma = Cov_annual = 252 * Cov_daily
sigma_i,daily = sqrt(Cov_daily(i,i))
sigma_i,annual = sqrt(Sigma(i,i))
Corr(i,j) = Cov_daily(i,j) / (sigma_i,daily * sigma_j,daily)
```

Use a deterministic two-pass covariance algorithm with compensated means and centered cross-products. No exponential weighting, shrinkage, factor covariance, winsorization, pairwise deletion, or nearest-PSD repair is part of v0.1. If either daily standard deviation is `<= 1e-15`, affected correlations are `UNAVAILABLE/DEGENERATE_CORRELATION` rather than zero.

Portfolio variance and contribution to annualized historical volatility are:

```text
variance_p = w' Sigma w
volatility_p = sqrt(max(variance_p, 0))
MCR_i = (Sigma w)_i / volatility_p
CCR_i = w_i * MCR_i
PCR_i = CCR_i / volatility_p
```

A variance in `[-1e-15, 0)` may be clamped to zero; a lower value is an error. Contributions require `volatility_p > 1e-15`. Negative contributions are valid and must not be clamped or absolutized. Conformance invariants are `sum(CCR)=volatility_p` and `sum(PCR)=1`, each within `1e-10`.

The only v0.1 market-data diversification measure is the volatility diversification ratio:

```text
DR = sum_i(w_i * sigma_i,annual) / volatility_p
```

For the supported domain, `DR >= 1` up to tolerance. It is neither a grade nor a number of independent bets.

## 4. Observable historical-behaviour clusters

Convert the frozen trailing correlation matrix to distance:

```text
d(i,j) = sqrt(0.5 * (1 - Corr(i,j)))
```

Apply deterministic complete-linkage agglomerative clustering. Merge only when complete-linkage distance is `<= sqrt(0.15)`, so every cross-pair correlation in a completed cluster is at least `0.70`. Resolve equal distances using lexicographically sorted `asset_id` lists. Order members lexicographically and final clusters by descending capital weight, then lexicographically. Singletons remain visible and groups receive neutral names such as `Behaviour group 1`.

When clustering is available, the first insight reports `N` positive-weight holdings, `K` observable clusters, and the largest cluster's capital share. This applies even when `K=N`; no separate dominance threshold is invented. It also reports the sample dates/count and quality flags. Clusters are descriptive, sample-dependent co-movement groups—not causal factors, proven risk sources, holdings overlap, permanent dependence, or forecasts. Cluster capital share is not cluster risk share.

When clustering is unavailable, the first insight falls back to deterministic capital concentration.

## 5. Static-share paths and drawdown

Historical replay and drawdown transplant current normalized weights to the first aligned date and use static shares without rebalancing:

```text
q_i = w_i / P_i,0
V_t = sum_i(q_i * P_i,t)
R_p,t = V_t / V_t-1 - 1
```

Thus `V_0=1`, weights drift with observed performance, and fees, taxes, slippage, cash flows, and rebalancing are absent. This is a counterfactual path for the submitted mix, not the user's actual history. Trailing risk metrics continue to use submitted as-of weights.

For `V_t > 0`:

```text
peak_t = max_{s<=t}(V_s)
drawdown_t = V_t / peak_t - 1
maximum_drawdown = min_t(drawdown_t)
```

The trough is the earliest minimum within absolute tolerance `1e-12`; its peak is the latest date at or before the trough attaining the associated running peak within relative tolerance `1e-12`. Recovery is the first later date with `V_t >= peak_value * (1 - 1e-12)`. Report peak/trough/recovery dates, calendar and aligned-observation durations, and underwater periods. Valid continuing coverage without recovery is `NOT_RECOVERED_BY_AS_OF`, not `UNAVAILABLE`.

## 6. Historical replay registry

Historical replay asks how the submitted current mix would have moved across an observed window under the documented static-share, currency, basis, and coverage assumptions. It does not claim the user held the assets then or that the event will repeat.

Registry `pfl-scenario-registry/0.1.0` contains these inclusive analytical windows:

| Episode ID | Start | End | Registry basis |
|---|---:|---:|---|
| `DOTCOM_TECH_UNWIND` | 2000-03-10 | 2002-10-09 | Nasdaq Composite closing peak to trough |
| `GFC_HOUSING_CREDIT` | 2007-10-09 | 2009-03-09 | S&P 500 closing peak to trough |
| `COVID_CRASH` | 2020-02-19 | 2020-03-23 | S&P 500 pre-crash closing peak to trough |
| `INFLATION_RATES_2022` | 2022-01-03 | 2022-12-30 | first through last S&P 500 trading session of 2022 |

The 2022 registry entry also records a diagnostic S&P 500 price peak-to-trough subwindow, `2022-01-03` through `2022-10-12`. These dates are versioned registry windows chosen for reproducibility, not universal definitions of when a crisis or regime started or ended. Changing them requires registry and methodology review.

Align the start to the first complete-case date on or after the requested start, within five calendar days; align the end to the last complete-case date on or before the requested end, also within five days. Every positive-weight asset must satisfy basis, FX, boundary, observation, and gap requirements. Otherwise the aggregate replay is unavailable.

An asset that did not exist cannot be silently replaced. A historical proxy requires a specific affirmative action for that asset, episode, and mapping; proxy identity, source, basis, rationale, affected dates, and limitation must be visible. Consent is `SESSION_ONLY`, cannot be preselected or reused for another episode, and is invalidated by changing the holding. Approved outputs carry `USES_PROXY` everywhere affected.

## 7. Hypothetical stress

A hypothetical stress is a visible constructed transformation with type `HYPOTHETICAL_STRESS`. It has no historical dates, probability, recovery estimate, or claim of calibration. The required disclosure is: “Illustrative assumptions, not a forecast or historical replay.”

For one resolved arithmetic shock `s_i >= -1` per asset:

```text
stressed_value_i = current_value_i * (1 + s_i)
contribution_i = w_i * s_i
portfolio_stress_return = sum_i(w_i * s_i)
```

A primary bucket may supply `s_i`; an explicit asset override replaces it. Shocks never stack silently.

For volatility multipliers `k_i >= 0`, original volatility vector `sigma`, correlation `R`, and `0 <= lambda <= 1`:

```text
sigma_i* = k_i * sigma_i
R* = (1 - lambda) R + lambda 11'
Sigma* = diag(sigma*) R* diag(sigma*)
```

Volatility/correlation stress changes stressed portfolio volatility only; it is not added to direct loss. A multi-shock reports direct return/contributions separately from stressed covariance/volatility.

Registry `pfl-scenario-registry/0.1.0` freezes the machinery, the bucket taxonomy—`AI_CORE`, `MEGA_GROWTH`, `BROAD_EQ`, `CYCLICAL_EQ`, `DEFENSIVE_EQ`, `GOV_SHORT`, `GOV_LONG`, `IG_CREDIT`, `HY_CREDIT`, `ENERGY`, `GOLD`, `CRYPTO`, `CASH`, `OTHER`—and these scenario IDs:

- `AI_GROWTH_BUBBLE_DEFLATION`
- `SEVERE_RECESSION`
- `CREDIT_LIQUIDITY_CRISIS`
- `GEOPOLITICAL_ENERGY_SHOCK`
- `RENEWED_INFLATION_RATES`
- `BROAD_EQUITY_CRASH_CORRELATION_CONVERGENCE`
- `CRYPTO_CRASH`

Production default magnitudes are **not frozen**. Numeric scenario vectors in the conformance contract are test vectors used only to prove identical formula execution. They are not forecasts, recommendations, calibrated estimates, or product defaults. Every future production magnitude requires separate approval and versioning. Bucket membership must be visible and maintained or user-confirmed; it is never inferred from cluster membership or a security name.

## 8. Remove/change one holding

These are deterministic counterfactuals, not recommendations. Removing holding `j`, when `w_j < 1`, reallocates proportionally:

```text
w'_j = 0
w'_i = w_i / (1 - w_j), i != j
```

Changing `j` to target normalized weight `0 <= x <= 1`, when `w_j < 1`, uses:

```text
w'_j = x
w'_i = w_i * (1 - x) / (1 - w_j), i != j
```

A sole holding cannot be reduced without another explicit holding and is `UNAVAILABLE/INVALID_COUNTERFACTUAL`. Recompute portfolio-level metrics and report `delta_m = counterfactual_m - baseline_m`; covariance, correlation, and cluster membership remain unchanged when assets and estimation window are unchanged.

## 9. Determinism and conformance

- Canonical asset order is ascending Unicode code-point `asset_id`; dates use ascending ISO calendar order.
- Use compensated summation for weight sums, dot products, and wealth aggregation.
- Do not round intermediate values. JSON numbers must round-trip as binary64; non-finite values are forbidden and signed zero serializes as `0`.
- Statuses, IDs, dates, array order, booleans, null placement, and cluster membership compare exactly.
- Weight/concentration comparisons use `abs_tol=1e-12`, `rel_tol=1e-12`.
- Market-data paths, stress, volatility, covariance, correlation, contribution, diversification, and drawdown use `abs_tol=1e-10`, `rel_tol=1e-9`.
- Weight-sum and Euler invariants use absolute error `<= 1e-10`.

The fixture contract is a language-neutral contract DSL, not a claim of executable JSON Schema conformance. Applicable end-to-end/data-derived fixtures must declare units, reporting currency, return basis, dates, provenance, and observation count. Frozen expected values change only through explicit fixture and methodology-version review.
