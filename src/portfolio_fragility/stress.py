"""Explicit hypothetical direct and covariance stress machinery."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .models import ReasonCode, Status
from .validation import (
    compensated_dot,
    enforce_finite_result,
    neumaier_sum,
    unavailable,
    validate_square_matrix,
    validate_weight_vector,
)

HYPOTHETICAL_DISCLOSURE = "Illustrative assumptions, not a forecast or historical replay."
SCENARIO_BUCKETS = (
    "AI_CORE",
    "MEGA_GROWTH",
    "BROAD_EQ",
    "CYCLICAL_EQ",
    "DEFENSIVE_EQ",
    "GOV_SHORT",
    "GOV_LONG",
    "IG_CREDIT",
    "HY_CREDIT",
    "ENERGY",
    "GOLD",
    "CRYPTO",
    "CASH",
    "OTHER",
)


def resolve_shocks(
    asset_ids: Sequence[str],
    primary_buckets: Sequence[str],
    bucket_shocks: Mapping[str, float],
    asset_overrides: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if len(asset_ids) != len(primary_buckets):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Every asset must have exactly one explicit primary scenario bucket.",
            affected_asset_ids=asset_ids,
            required={"bucket_count": len(asset_ids)},
            observed={"bucket_count": len(primary_buckets)},
        )
    invalid_buckets = sorted(set(primary_buckets) - set(SCENARIO_BUCKETS))
    if invalid_buckets:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Primary scenario buckets must use the frozen registry taxonomy.",
            affected_asset_ids=[
                asset_id
                for asset_id, bucket in zip(asset_ids, primary_buckets, strict=True)
                if bucket in invalid_buckets
            ],
            required={"scenario_buckets": list(SCENARIO_BUCKETS)},
            observed={"invalid_buckets": invalid_buckets},
        )
    overrides = dict(asset_overrides or {})
    unknown = sorted(set(overrides) - set(asset_ids))
    if unknown:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset shock overrides contain unknown asset identifiers.",
            affected_asset_ids=unknown,
            required={"asset_override_ids": list(asset_ids)},
            observed={"unknown_asset_ids": unknown},
        )
    resolved: list[float] = []
    sources: list[str] = []
    for asset_id, bucket in zip(asset_ids, primary_buckets, strict=True):
        if asset_id in overrides:
            shock = overrides[asset_id]
            source = "ASSET_OVERRIDE"
        elif bucket in bucket_shocks:
            shock = bucket_shocks[bucket]
            source = "PRIMARY_BUCKET"
        else:
            shock = 0.0
            source = "UNSPECIFIED_ZERO"
        if (
            isinstance(shock, bool)
            or not isinstance(shock, (int, float))
            or not math.isfinite(shock)
            or shock < -1.0
        ):
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Direct arithmetic shocks must be finite and at least -1.",
                affected_asset_ids=[asset_id],
                required={"shock_minimum": -1},
                observed={"shock": shock},
            )
        resolved.append(float(shock))
        sources.append(source)
    return enforce_finite_result({
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "resolved_direct_shocks": resolved,
        "shock_sources": sources,
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)


def direct_stress(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    resolved_direct_shocks: Sequence[float],
) -> dict[str, Any]:
    try:
        validate_weight_vector(asset_ids, normalized_weights)
    except ValueError as error:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            str(error),
            affected_asset_ids=asset_ids,
            required={"weights_sum": 1},
            observed={"weights": list(normalized_weights)},
        )
    if len(resolved_direct_shocks) != len(asset_ids) or any(
        isinstance(shock, bool)
        or not isinstance(shock, (int, float))
        or not math.isfinite(shock)
        or shock < -1.0
        for shock in resolved_direct_shocks
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Resolved direct shocks must match assets and be finite values at least -1.",
            affected_asset_ids=asset_ids,
            required={"shock_minimum": -1, "shock_count": len(asset_ids)},
            observed={"shock_count": len(resolved_direct_shocks)},
        )
    contributions = [
        weight * shock
        for weight, shock in zip(normalized_weights, resolved_direct_shocks, strict=True)
    ]
    stress_return = neumaier_sum(contributions)
    return enforce_finite_result({
        "status": Status.OK.value,
        "asset_contributions": contributions,
        "portfolio_stress_return": stress_return,
        "stressed_portfolio_value_per_unit": 1.0 + stress_return,
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)


def covariance_stress(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    annual_volatility: Sequence[float],
    correlation: Sequence[Sequence[float]],
    volatility_multipliers: Sequence[float],
    correlation_convergence_lambda: float,
) -> dict[str, Any]:
    try:
        validate_weight_vector(asset_ids, normalized_weights)
        validate_square_matrix(asset_ids, correlation)
    except ValueError as error:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            str(error),
            affected_asset_ids=asset_ids,
            required={"correlation": "finite symmetric square matrix"},
            observed={"asset_count": len(asset_ids)},
        )
    size = len(asset_ids)
    invalid_correlation = any(
        abs(correlation[index][index] - 1.0) > 1e-12 for index in range(size)
    ) or any(
        value < -1.0 - 1e-12 or value > 1.0 + 1e-12
        for row in correlation
        for value in row
    )
    if invalid_correlation:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Correlation must have a unit diagonal and values in [-1, 1].",
            affected_asset_ids=asset_ids,
            required={"correlation_diagonal": 1, "correlation_range": [-1, 1]},
            observed={"invalid_correlation": True},
        )
    if len(annual_volatility) != size or len(volatility_multipliers) != size:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Volatility vectors must match asset identifiers.",
            affected_asset_ids=asset_ids,
            required={"vector_length": size},
            observed={
                "volatility_length": len(annual_volatility),
                "multiplier_length": len(volatility_multipliers),
            },
        )
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in annual_volatility
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Annual volatility values must be finite and non-negative.",
            affected_asset_ids=asset_ids,
            required={"volatility_minimum": 0},
            observed={"invalid_volatility": True},
        )
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in volatility_multipliers
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Volatility multipliers must be finite and non-negative.",
            affected_asset_ids=asset_ids,
            required={"volatility_multiplier_minimum": 0},
            observed={"invalid_multiplier": True},
        )
    if (
        isinstance(correlation_convergence_lambda, bool)
        or not isinstance(correlation_convergence_lambda, (int, float))
        or not math.isfinite(correlation_convergence_lambda)
        or not 0 <= correlation_convergence_lambda <= 1
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Correlation convergence lambda must lie in [0, 1].",
            affected_asset_ids=asset_ids,
            required={"lambda_range": [0, 1]},
            observed={"lambda": correlation_convergence_lambda},
        )
    stressed_volatility = [
        sigma * multiplier
        for sigma, multiplier in zip(annual_volatility, volatility_multipliers, strict=True)
    ]
    stressed_correlation = [
        [
            (1.0 - correlation_convergence_lambda) * correlation[row][column]
            + correlation_convergence_lambda
            for column in range(size)
        ]
        for row in range(size)
    ]
    stressed_covariance = [
        [
            stressed_volatility[row]
            * stressed_correlation[row][column]
            * stressed_volatility[column]
            for column in range(size)
        ]
        for row in range(size)
    ]
    covariance_times_weights = [
        compensated_dot(row, normalized_weights) for row in stressed_covariance
    ]
    variance = compensated_dot(normalized_weights, covariance_times_weights)
    if variance < -1e-15:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Stressed covariance produces a materially negative variance.",
            affected_asset_ids=asset_ids,
            required={"portfolio_variance_minimum": -1e-15},
            observed={"portfolio_variance": variance},
        )
    variance = max(variance, 0.0)
    return enforce_finite_result({
        "status": Status.OK.value,
        "stressed_asset_volatility": stressed_volatility,
        "stressed_correlation": stressed_correlation,
        "stressed_covariance": stressed_covariance,
        "stressed_portfolio_variance": variance,
        "stressed_portfolio_volatility": math.sqrt(variance),
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)


def multi_stress(
    *,
    direct_result: dict[str, Any],
    covariance_result: dict[str, Any],
) -> dict[str, Any]:
    if direct_result.get("status") != Status.OK.value:
        return direct_result
    if covariance_result.get("status") != Status.OK.value:
        return covariance_result
    return enforce_finite_result({
        "status": Status.OK.value,
        "semantics": "HYPOTHETICAL_STRESS",
        "direct": direct_result,
        "covariance": covariance_result,
        "required_disclosure": HYPOTHETICAL_DISCLOSURE,
        "quality_flags": [],
    })
