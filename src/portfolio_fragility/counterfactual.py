"""Remove/change-one-holding deterministic counterfactuals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .concentration import concentration_metrics
from .models import ReasonCode, Status
from .risk import portfolio_risk
from .validation import (
    WEIGHT_TOLERANCE,
    enforce_finite_result,
    neumaier_sum,
    unavailable,
    validate_weight_vector,
)


def _finish_weights(weights: list[float]) -> list[float]:
    residual = 1.0 - neumaier_sum(weights)
    positive = [index for index, weight in enumerate(weights) if weight > 0]
    if abs(residual) > WEIGHT_TOLERANCE or not positive:
        raise ValueError("counterfactual weights do not normalize within tolerance")
    weights[positive[-1]] += residual
    return weights


def remove_holding(
    asset_ids: Sequence[str], normalized_weights: Sequence[float], asset_id: str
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
    if asset_id not in asset_ids:
        return unavailable(
            ReasonCode.INVALID_COUNTERFACTUAL,
            f"Cannot remove unknown holding {asset_id}.",
            affected_asset_ids=[asset_id],
            required={"asset_id": list(asset_ids)},
            observed={"asset_id": asset_id},
        )
    selected = list(asset_ids).index(asset_id)
    old_weight = normalized_weights[selected]
    other_positive = any(
        index != selected and weight > 0
        for index, weight in enumerate(normalized_weights)
    )
    if not other_positive:
        return unavailable(
            ReasonCode.INVALID_COUNTERFACTUAL,
            "A sole holding cannot be removed without another explicit holding.",
            affected_asset_ids=[asset_id],
            required={"other_positive_holding": True},
            observed={"selected_weight": old_weight},
        )
    other_total = neumaier_sum(
        weight for index, weight in enumerate(normalized_weights) if index != selected
    )
    weights = [
        0.0 if index == selected else weight / other_total
        for index, weight in enumerate(normalized_weights)
    ]
    return enforce_finite_result({
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "normalized_weights": _finish_weights(weights),
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)


def change_holding(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    asset_id: str,
    target_normalized_weight: float,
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
    if (
        asset_id not in asset_ids
        or isinstance(target_normalized_weight, bool)
        or not isinstance(target_normalized_weight, (int, float))
        or not 0 <= target_normalized_weight <= 1
    ):
        return unavailable(
            ReasonCode.INVALID_COUNTERFACTUAL,
            "The holding must exist and its target normalized weight must lie in [0, 1].",
            affected_asset_ids=[asset_id],
            required={"target_normalized_weight_range": [0, 1]},
            observed={"target_normalized_weight": target_normalized_weight},
        )
    selected = list(asset_ids).index(asset_id)
    old_weight = normalized_weights[selected]
    other_positive = any(
        index != selected and weight > 0
        for index, weight in enumerate(normalized_weights)
    )
    if not other_positive and target_normalized_weight < 1.0:
        return unavailable(
            ReasonCode.INVALID_COUNTERFACTUAL,
            "A sole holding cannot be reduced without another explicit holding.",
            affected_asset_ids=[asset_id],
            required={"other_positive_holding": True},
            observed={"selected_weight": old_weight},
        )
    if not other_positive:
        weights = list(normalized_weights)
    else:
        other_total = neumaier_sum(
            weight for index, weight in enumerate(normalized_weights) if index != selected
        )
        scale = (1.0 - target_normalized_weight) / other_total
        weights = [
            target_normalized_weight if index == selected else weight * scale
            for index, weight in enumerate(normalized_weights)
        ]
    return enforce_finite_result({
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "normalized_weights": _finish_weights(weights),
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)


def counterfactual_analysis(
    asset_ids: Sequence[str],
    baseline_weights: Sequence[float],
    annual_covariance: Sequence[Sequence[float]],
    *,
    remove_asset_id: str | None = None,
    change_asset_id: str | None = None,
    target_normalized_weight: float | None = None,
    cluster_membership: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    if (remove_asset_id is None) == (change_asset_id is None):
        return unavailable(
            ReasonCode.INVALID_COUNTERFACTUAL,
            "Specify exactly one remove or change operation.",
            affected_asset_ids=asset_ids,
            required={"operation_count": 1},
            observed={"operation_count": int(remove_asset_id is not None) + int(change_asset_id is not None)},
        )
    canonical_clusters: list[list[str]] | None = None
    if cluster_membership is not None:
        canonical_clusters = [list(cluster) for cluster in cluster_membership]
        flattened = [asset_id for cluster in canonical_clusters for asset_id in cluster]
        if (
            any(cluster != sorted(cluster) or not cluster for cluster in canonical_clusters)
            or sorted(flattened) != list(asset_ids)
            or len(flattened) != len(set(flattened))
        ):
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Cluster membership must be a canonical partition of the portfolio assets.",
                affected_asset_ids=asset_ids,
                required={"cluster_membership": "canonical asset partition"},
                observed={"cluster_membership": canonical_clusters},
            )
    changed = (
        remove_holding(asset_ids, baseline_weights, remove_asset_id)
        if remove_asset_id is not None
        else change_holding(
            asset_ids,
            baseline_weights,
            change_asset_id or "",
            target_normalized_weight if target_normalized_weight is not None else float("nan"),
        )
    )
    if changed["status"] != Status.OK.value:
        return changed
    baseline_concentration = concentration_metrics(asset_ids, baseline_weights)
    changed_concentration = concentration_metrics(asset_ids, changed["normalized_weights"])
    baseline_risk = portfolio_risk(asset_ids, baseline_weights, annual_covariance)
    changed_risk = portfolio_risk(asset_ids, changed["normalized_weights"], annual_covariance)
    if baseline_risk["status"] != Status.OK.value:
        return baseline_risk
    if changed_risk["status"] != Status.OK.value:
        return changed_risk
    metric_names = ("hhi", "effective_holdings")
    risk_names = ("portfolio_variance", "portfolio_volatility", "diversification_ratio")
    deltas = {
        name: changed_concentration[name] - baseline_concentration[name] for name in metric_names
    }
    deltas.update({name: changed_risk[name] - baseline_risk[name] for name in risk_names})
    return enforce_finite_result({
        "status": Status.OK.value,
        "baseline_weights": list(baseline_weights),
        "counterfactual_weights": changed["normalized_weights"],
        "baseline": {**{name: baseline_concentration[name] for name in metric_names}, **{name: baseline_risk[name] for name in risk_names}},
        "counterfactual": {**{name: changed_concentration[name] for name in metric_names}, **{name: changed_risk[name] for name in risk_names}},
        "deltas": deltas,
        "covariance_unchanged": True,
        "cluster_membership_unchanged": canonical_clusters is not None,
        "cluster_membership": canonical_clusters,
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)
