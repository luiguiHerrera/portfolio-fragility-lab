"""Input validation and deterministic numeric helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .models import ReasonCode, Status, UnavailableResult

WEIGHT_TOLERANCE = 1e-12
MARKET_ABSOLUTE_TOLERANCE = 1e-10
MARKET_RELATIVE_TOLERANCE = 1e-9


def neumaier_sum(values: Iterable[float]) -> float:
    total = 0.0
    compensation = 0.0
    for value in values:
        next_total = total + value
        if abs(total) >= abs(value):
            compensation += (total - next_total) + value
        else:
            compensation += (value - next_total) + total
        total = next_total
    result = total + compensation
    return 0.0 if result == 0.0 else result


def compensated_dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("dot-product vectors must have equal length")
    return neumaier_sum(a * b for a, b in zip(left, right, strict=True))


def unavailable(
    reason: ReasonCode,
    message: str,
    *,
    affected_asset_ids: Iterable[str] = (),
    required: Mapping[str, Any] | None = None,
    observed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return UnavailableResult(
        reason,
        message,
        tuple(affected_asset_ids),
        dict(required or {}),
        dict(observed or {}),
    ).to_dict()


def normalize_weights(
    holdings: Iterable[tuple[str, float]],
) -> dict[str, Any]:
    rows = list(holdings)
    if not rows:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "At least one holding is required.",
            required={"positive_holdings_minimum": 1},
            observed={"holding_count": 0},
        )

    seen: set[str] = set()
    invalid_ids: list[str] = []
    unsupported_ids: list[str] = []
    for asset_id, raw_weight in rows:
        if not isinstance(asset_id, str) or not asset_id or asset_id in seen:
            invalid_ids.append(str(asset_id))
        seen.add(asset_id)
        if (
            isinstance(raw_weight, bool)
            or not isinstance(raw_weight, (int, float))
            or not math.isfinite(raw_weight)
        ):
            invalid_ids.append(str(asset_id))
        elif raw_weight < 0:
            unsupported_ids.append(asset_id)

    if unsupported_ids:
        return unavailable(
            ReasonCode.UNSUPPORTED_PORTFOLIO,
            "Short or leveraged portfolio weights are unsupported in v0.1.",
            affected_asset_ids=unsupported_ids,
            required={"raw_weight": "finite number >= 0"},
            observed={"negative_weight_asset_ids": sorted(set(unsupported_ids))},
        )
    if invalid_ids:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Holding identifiers must be unique non-empty strings and weights must be finite.",
            affected_asset_ids=invalid_ids,
            required={"asset_id": "unique non-empty string", "raw_weight": "finite number >= 0"},
            observed={"invalid_asset_ids": sorted(set(invalid_ids))},
        )

    positive = sorted(
        ((asset_id, float(raw_weight)) for asset_id, raw_weight in rows if raw_weight > 0),
        key=lambda row: row[0],
    )
    if not positive:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "At least one holding weight must be positive.",
            affected_asset_ids=(asset_id for asset_id, _ in rows),
            required={"positive_holdings_minimum": 1},
            observed={"positive_holdings": 0},
        )

    raw_total = neumaier_sum(weight for _, weight in positive)
    if not math.isfinite(raw_total) or raw_total <= 0:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "The positive weight total must be finite.",
            affected_asset_ids=(asset_id for asset_id, _ in positive),
            required={"raw_weight_total": "finite number > 0"},
            observed={"raw_weight_total": raw_total},
        )

    asset_ids = [asset_id for asset_id, _ in positive]
    weights = [raw_weight / raw_total for _, raw_weight in positive]
    residual = 1.0 - neumaier_sum(weights)
    if residual:
        if abs(residual) > WEIGHT_TOLERANCE:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Normalized weights did not sum to one within tolerance.",
                affected_asset_ids=asset_ids,
                required={"absolute_residual_maximum": WEIGHT_TOLERANCE},
                observed={"residual": residual},
            )
        weights[-1] += residual

    return {
        "status": Status.OK.value,
        "asset_ids": asset_ids,
        "normalized_weights": weights,
        "raw_weight_total": raw_total,
        "normalization_applied": abs(raw_total - 1.0) > WEIGHT_TOLERANCE,
        "quality_flags": [],
    }


def validate_weight_vector(asset_ids: Sequence[str], weights: Sequence[float]) -> None:
    if len(asset_ids) != len(weights) or not asset_ids:
        raise ValueError("asset_ids and weights must be non-empty and have equal length")
    if list(asset_ids) != sorted(asset_ids) or len(set(asset_ids)) != len(asset_ids):
        raise ValueError("asset_ids must be unique and in canonical order")
    if any(isinstance(weight, bool) or not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must be finite and non-negative")
    if abs(neumaier_sum(weights) - 1.0) > WEIGHT_TOLERANCE:
        raise ValueError("weights must sum to one within 1e-12")


def validate_square_matrix(asset_ids: Sequence[str], matrix: Sequence[Sequence[float]]) -> None:
    size = len(asset_ids)
    if size == 0 or len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("matrix must be square and match asset_ids")
    for row in matrix:
        if any(isinstance(value, bool) or not math.isfinite(value) for value in row):
            raise ValueError("matrix values must be finite")
    for row_index in range(size):
        for column_index in range(row_index + 1, size):
            if abs(matrix[row_index][column_index] - matrix[column_index][row_index]) > 1e-12:
                raise ValueError("matrix must be symmetric")
