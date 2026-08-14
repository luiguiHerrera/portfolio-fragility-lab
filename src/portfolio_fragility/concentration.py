"""Capital-concentration metrics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from .models import Status
from .validation import enforce_finite_result, neumaier_sum, normalize_weights, validate_weight_vector


def concentration_metrics(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    *,
    top_n: Sequence[int] = (),
) -> dict[str, Any]:
    validate_weight_vector(asset_ids, normalized_weights)
    hhi = neumaier_sum(weight * weight for weight in normalized_weights)
    result: dict[str, Any] = {
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "normalized_weights": list(normalized_weights),
        "hhi": hhi,
        "effective_holdings": 1.0 / hhi,
        "quality_flags": [],
    }
    if top_n:
        descending = sorted(normalized_weights, reverse=True)
        result["top_n_concentration"] = {
            str(n): neumaier_sum(descending[: min(n, len(descending))])
            for n in sorted(set(top_n))
            if n > 0
        }
    return enforce_finite_result(result, affected_asset_ids=asset_ids)


def concentration_from_holdings(
    holdings: Iterable[tuple[str, float]], *, top_n: Sequence[int] = ()
) -> dict[str, Any]:
    normalized = normalize_weights(holdings)
    if normalized["status"] != Status.OK.value:
        return normalized
    result = concentration_metrics(
        normalized["asset_ids"], normalized["normalized_weights"], top_n=top_n
    )
    if normalized["normalization_applied"]:
        result["normalization_applied"] = True
        result["raw_weight_total"] = normalized["raw_weight_total"]
    return result
