"""Portfolio variance, volatility, risk contributions, and diversification."""

from __future__ import annotations

import math
from collections.abc import Sequence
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

ZERO_PORTFOLIO_VOLATILITY_THRESHOLD = 1e-15


def portfolio_risk(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    annual_covariance: Sequence[Sequence[float]],
) -> dict[str, Any]:
    try:
        validate_weight_vector(asset_ids, normalized_weights)
        validate_square_matrix(asset_ids, annual_covariance)
    except ValueError as error:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            str(error),
            affected_asset_ids=asset_ids,
            required={"covariance": "finite symmetric square matrix", "weights_sum": 1},
            observed={"asset_count": len(asset_ids)},
        )
    negative_diagonal = [
        asset_ids[index]
        for index in range(len(asset_ids))
        if annual_covariance[index][index] < -1e-15
    ]
    if negative_diagonal:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Covariance diagonal cannot contain negative variances.",
            affected_asset_ids=negative_diagonal,
            required={"variance_minimum": -1e-15},
            observed={"negative_variance_asset_ids": negative_diagonal},
        )

    covariance_times_weights = [
        compensated_dot(row, normalized_weights) for row in annual_covariance
    ]
    variance = compensated_dot(normalized_weights, covariance_times_weights)
    if variance < -1e-15:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "The covariance input produces a materially negative portfolio variance.",
            affected_asset_ids=asset_ids,
            required={"portfolio_variance_minimum": -1e-15},
            observed={"portfolio_variance": variance},
        )
    if variance < 0:
        variance = 0.0
    volatility = math.sqrt(variance)
    if volatility <= ZERO_PORTFOLIO_VOLATILITY_THRESHOLD:
        return unavailable(
            ReasonCode.ZERO_PORTFOLIO_VOLATILITY,
            "Risk contributions are unavailable for a zero-volatility portfolio.",
            affected_asset_ids=asset_ids,
            required={
                "portfolio_volatility_minimum_exclusive": ZERO_PORTFOLIO_VOLATILITY_THRESHOLD
            },
            observed={"portfolio_volatility": volatility},
        )

    marginal = [value / volatility for value in covariance_times_weights]
    component = [
        weight * contribution
        for weight, contribution in zip(normalized_weights, marginal, strict=True)
    ]
    percentage = [value / volatility for value in component]
    asset_volatility = [
        math.sqrt(max(float(annual_covariance[index][index]), 0.0))
        for index in range(len(asset_ids))
    ]
    diversification_ratio = (
        neumaier_sum(
            weight * sigma
            for weight, sigma in zip(normalized_weights, asset_volatility, strict=True)
        )
        / volatility
    )
    return enforce_finite_result({
        "status": Status.OK.value,
        "covariance_times_weights": covariance_times_weights,
        "portfolio_variance": variance,
        "portfolio_volatility": volatility,
        "marginal_contribution": marginal,
        "component_contribution": component,
        "percentage_contribution": percentage,
        "diversification_ratio": diversification_ratio,
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)


def euler_errors(result: dict[str, Any]) -> tuple[float, float]:
    if result.get("status") != Status.OK.value:
        raise ValueError("Euler errors require an available risk result")
    volatility = result["portfolio_volatility"]
    return (
        abs(neumaier_sum(result["component_contribution"]) - volatility),
        abs(neumaier_sum(result["percentage_contribution"]) - 1.0),
    )
