"""Deterministic complete-linkage observable-behaviour clustering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .models import QualityFlag, ReasonCode, Status, ordered_quality_flags
from .validation import (
    enforce_finite_result,
    neumaier_sum,
    unavailable,
    validate_square_matrix,
    validate_weight_vector,
)

CORRELATION_THRESHOLD = 0.70
DISTANCE_THRESHOLD = math.sqrt(0.15)


def behaviour_clusters(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    correlation: Sequence[Sequence[float]],
    *,
    observation_count: int,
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
    if len(asset_ids) < 3:
        return unavailable(
            ReasonCode.INSUFFICIENT_HOLDINGS,
            "Behaviour clustering requires at least three positive-weight holdings.",
            affected_asset_ids=asset_ids,
            required={"positive_weight_holdings_minimum": 3},
            observed={"positive_weight_holdings": len(asset_ids)},
        )
    if observation_count < 60:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "Behaviour clustering requires at least 60 aligned returns.",
            affected_asset_ids=asset_ids,
            required={"aligned_returns_minimum": 60},
            observed={"aligned_returns": observation_count},
        )
    for row_index, row in enumerate(correlation):
        if abs(row[row_index] - 1.0) > 1e-12:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Correlation diagonal must equal one.",
                affected_asset_ids=[asset_ids[row_index]],
                required={"correlation_diagonal": 1},
                observed={"value": row[row_index]},
            )
        if any(value < -1.0 - 1e-12 or value > 1.0 + 1e-12 for value in row):
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Correlation values must lie in [-1, 1].",
                affected_asset_ids=asset_ids,
                required={"correlation_range": [-1, 1]},
                observed={"out_of_range": True},
            )

    index = {asset_id: position for position, asset_id in enumerate(asset_ids)}

    def pair_distance(left: str, right: str) -> float:
        value = correlation[index[left]][index[right]]
        value = min(1.0, max(-1.0, value))
        return math.sqrt(0.5 * (1.0 - value))

    def complete_distance(left: tuple[str, ...], right: tuple[str, ...]) -> float:
        return max(pair_distance(a, b) for a in left for b in right)

    def meets_merge_threshold(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
        return all(
            correlation[index[a]][index[b]] >= CORRELATION_THRESHOLD
            for a in left
            for b in right
        )

    clusters: list[tuple[str, ...]] = [(asset_id,) for asset_id in asset_ids]
    while True:
        candidates: list[tuple[float, tuple[str, ...], tuple[str, ...], int, int]] = []
        for left_index in range(len(clusters)):
            for right_index in range(left_index + 1, len(clusters)):
                left, right = clusters[left_index], clusters[right_index]
                distance = complete_distance(left, right)
                if meets_merge_threshold(left, right):
                    candidates.append((distance, left, right, left_index, right_index))
        if not candidates:
            break
        _, left, right, left_index, right_index = min(
            candidates, key=lambda item: (item[0], item[1], item[2])
        )
        merged = tuple(sorted(left + right))
        clusters = [
            cluster
            for position, cluster in enumerate(clusters)
            if position not in (left_index, right_index)
        ]
        clusters.append(merged)
        clusters.sort()

    weight_by_asset = dict(zip(asset_ids, normalized_weights, strict=True))
    weighted_clusters = [
        (cluster, neumaier_sum(weight_by_asset[asset_id] for asset_id in cluster))
        for cluster in clusters
    ]
    weighted_clusters.sort(key=lambda item: (-item[1], item[0]))
    output_clusters = [
        {
            "cluster_id": f"BEHAVIOUR_GROUP_{position}",
            "asset_ids": list(cluster),
            "capital_weight": capital_weight,
        }
        for position, (cluster, capital_weight) in enumerate(weighted_clusters, start=1)
    ]
    flags = {QualityFlag.LOW_SAMPLE} if 60 <= observation_count <= 251 else set()
    return enforce_finite_result({
        "status": Status.OK.value,
        "holding_count": len(asset_ids),
        "cluster_count": len(output_clusters),
        "largest_cluster_capital_share": output_clusters[0]["capital_weight"],
        "clusters": output_clusters,
        "quality_flags": ordered_quality_flags(flags),
    }, affected_asset_ids=asset_ids)
