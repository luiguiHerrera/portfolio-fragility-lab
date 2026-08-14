"""Return alignment and deterministic sample statistics."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from .models import (
    AssetSeries,
    FxSeries,
    QualityFlag,
    ReasonCode,
    ReturnBasis,
    Status,
    ordered_quality_flags,
)
from .validation import neumaier_sum, unavailable

ZERO_VOLATILITY_THRESHOLD = 1e-15


def _canonical_observations(
    asset_id: str, observations: Sequence[Any]
) -> tuple[dict[date, float] | None, dict[str, Any] | None]:
    values: dict[date, float] = {}
    for observation in observations:
        value = float(observation.value)
        if not math.isfinite(value) or value <= 0:
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                f"{asset_id} contains a non-positive or non-finite observation.",
                affected_asset_ids=[asset_id],
                required={"observation_value": "finite number > 0"},
                observed={"date": observation.date.isoformat(), "value": value},
            )
        previous = values.get(observation.date)
        if previous is not None and previous != value:
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                f"{asset_id} contains conflicting duplicate observations.",
                affected_asset_ids=[asset_id],
                required={"duplicate_values": "identical"},
                observed={"date": observation.date.isoformat()},
            )
        values[observation.date] = value
    return values, None


def align_asset_series(
    series: Sequence[AssetSeries],
    reporting_currency: str,
    *,
    fx_series: Sequence[FxSeries] = (),
    price_only_opt_in_asset_ids: Sequence[str] = (),
) -> dict[str, Any]:
    if re.fullmatch(r"[A-Z]{3}", reporting_currency) is None:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Reporting currency is required.",
            required={"reporting_currency": "three-letter uppercase ISO-4217 code"},
            observed={"reporting_currency": reporting_currency},
        )
    if not series:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "At least one asset series is required.",
            required={"asset_series_minimum": 1},
            observed={"asset_series_count": 0},
        )

    ordered = sorted(series, key=lambda item: item.asset_id)
    asset_ids = [item.asset_id for item in ordered]
    if len(set(asset_ids)) != len(asset_ids):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset series identifiers must be unique.",
            affected_asset_ids=asset_ids,
            required={"asset_id": "unique"},
            observed={"asset_ids": asset_ids},
        )
    invalid_currency_assets = [
        item.asset_id for item in ordered if re.fullmatch(r"[A-Z]{3}", item.currency) is None
    ]
    if invalid_currency_assets:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset currencies must be three-letter uppercase ISO-4217 codes.",
            affected_asset_ids=invalid_currency_assets,
            required={"currency": "three-letter uppercase ISO-4217 code"},
            observed={"invalid_currency_asset_ids": invalid_currency_assets},
        )

    opted_in = set(price_only_opt_in_asset_ids)
    unknown_opt_ins = sorted(opted_in - set(asset_ids))
    if unknown_opt_ins:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Price-only opt-in contains unknown asset identifiers.",
            affected_asset_ids=unknown_opt_ins,
            required={"price_only_opt_in_asset_ids": asset_ids},
            observed={"unknown_asset_ids": unknown_opt_ins},
        )
    price_only = {
        item.asset_id
        for item in ordered
        if item.return_basis == ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED
    }
    unadjusted = [
        item.asset_id for item in ordered if item.return_basis == ReturnBasis.UNADJUSTED_PRICE
    ]
    if unadjusted:
        return unavailable(
            ReasonCode.UNADJUSTED_PRICE,
            "Raw unadjusted prices are not supported.",
            affected_asset_ids=unadjusted,
            required={"return_basis": "TOTAL_RETURN or explicitly consented PRICE_RETURN_SPLIT_ADJUSTED"},
            observed={"return_basis": ReturnBasis.UNADJUSTED_PRICE.value},
        )
    not_consented = sorted(price_only - opted_in)
    if not_consented:
        return unavailable(
            ReasonCode.UNAVAILABLE_PRICE_ONLY,
            "Price-only history requires explicit opt-in.",
            affected_asset_ids=not_consented,
            required={"price_only_opt_in": True},
            observed={"price_only_opt_in": False},
        )

    fx_lookup: dict[tuple[str, str], FxSeries] = {}
    for item in fx_series:
        key = (item.reporting_currency, item.local_currency)
        if key in fx_lookup:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "FX series currency pairs must be unique.",
                required={"fx_currency_pair": "unique"},
                observed={"duplicate_currency_pair": f"{key[0]}_PER_{key[1]}"},
            )
        fx_lookup[key] = item
    converted: dict[str, dict[date, float]] = {}
    for item in ordered:
        local_values, error = _canonical_observations(item.asset_id, item.observations)
        if error:
            return error
        assert local_values is not None
        if item.currency == reporting_currency:
            converted[item.asset_id] = local_values
            continue
        fx = fx_lookup.get((reporting_currency, item.currency))
        if fx is None:
            return unavailable(
                ReasonCode.FX_UNAVAILABLE,
                f"FX history is unavailable for {item.currency} to {reporting_currency}.",
                affected_asset_ids=[item.asset_id],
                required={"currency_pair": f"{reporting_currency}_PER_{item.currency}"},
                observed={"fx_series": False},
            )
        fx_values, error = _canonical_observations(
            f"{reporting_currency}_PER_{item.currency}", fx.observations
        )
        if error:
            return error
        assert fx_values is not None
        missing_fx_dates = sorted(set(local_values) - set(fx_values))
        if missing_fx_dates:
            return unavailable(
                ReasonCode.FX_UNAVAILABLE,
                f"FX history is incomplete for {item.currency} to {reporting_currency}.",
                affected_asset_ids=[item.asset_id],
                required={"fx_on_each_local_valuation_date": True},
                observed={"missing_fx_dates": [day.isoformat() for day in missing_fx_dates]},
            )
        converted[item.asset_id] = {
            day: value * fx_values[day]
            for day, value in local_values.items()
            if day in fx_values
        }

    common_dates = sorted(set.intersection(*(set(values) for values in converted.values())))
    if len(common_dates) < 2:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "Fewer than two complete-case valuation dates are available.",
            affected_asset_ids=asset_ids,
            required={"aligned_valuations_minimum": 2},
            observed={"aligned_valuations": len(common_dates)},
        )

    flags: set[QualityFlag] = set()
    if price_only:
        flags.add(QualityFlag.PRICE_RETURN_ONLY)
        if len(price_only) != len(ordered):
            flags.add(QualityFlag.MIXED_RETURN_BASIS)
    limitations: list[str] = []
    if price_only:
        limitations.append(
            "Price-return-only approximation: distributions are omitted for "
            + ", ".join(sorted(price_only))
            + "."
        )
    if price_only and len(price_only) != len(ordered):
        limitations.append("Mixed return bases are present; this result is not total return.")
    provenance = {
        "assets": [
            {
                "asset_id": item.asset_id,
                "source": item.coverage.source,
                "provenance": item.coverage.provenance,
            }
            for item in ordered
        ],
        "fx": [
            {
                "currency_pair": f"{item.reporting_currency}_PER_{item.local_currency}",
                "provenance": item.provenance,
            }
            for item in sorted(
                fx_series, key=lambda value: (value.reporting_currency, value.local_currency)
            )
            if any(
                asset.currency == item.local_currency
                and item.reporting_currency == reporting_currency
                for asset in ordered
            )
        ],
    }
    return {
        "status": Status.OK.value,
        "asset_ids": asset_ids,
        "dates": [day.isoformat() for day in common_dates],
        "values": [[converted[asset_id][day] for asset_id in asset_ids] for day in common_dates],
        "return_basis": (
            ReturnBasis.TOTAL_RETURN.value
            if not price_only
            else ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED.value
        ),
        "reporting_currency": reporting_currency,
        "limitations": limitations,
        "provenance": provenance,
        "quality_flags": ordered_quality_flags(flags),
    }


def simple_returns(
    dates: Sequence[str], values: Sequence[Sequence[float]], *, exclude_gaps: bool = True
) -> dict[str, Any]:
    if len(dates) != len(values) or len(dates) < 2:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "At least two aligned valuation dates are required.",
            required={"aligned_valuations_minimum": 2},
            observed={"aligned_valuations": len(dates)},
        )
    parsed_dates = [date.fromisoformat(day) for day in dates]
    width = len(values[0])
    if width == 0 or any(len(row) != width for row in values):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Aligned values must be a non-empty rectangular matrix.",
            required={"values": "rectangular matrix"},
            observed={"rows": len(values)},
        )
    returns: list[list[float]] = []
    return_dates: list[str] = []
    excluded_gap_end_dates: list[str] = []
    for index in range(1, len(parsed_dates)):
        gap = (parsed_dates[index] - parsed_dates[index - 1]).days
        if gap <= 0:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Dates must be unique and strictly ascending.",
                required={"date_order": "strictly ascending"},
                observed={"date": dates[index]},
            )
        if gap > 7 and exclude_gaps:
            excluded_gap_end_dates.append(dates[index])
            continue
        row: list[float] = []
        for previous, current in zip(values[index - 1], values[index], strict=True):
            if not math.isfinite(previous) or not math.isfinite(current) or previous <= 0 or current <= 0:
                return unavailable(
                    ReasonCode.INVALID_INPUT,
                    "Aligned values must be finite and positive.",
                    required={"value": "finite number > 0"},
                    observed={"return_end_date": dates[index]},
                )
            row.append(current / previous - 1.0)
        returns.append(row)
        return_dates.append(dates[index])
    flags = [QualityFlag.GAPPED_SERIES.value] if excluded_gap_end_dates else []
    return {
        "status": Status.OK.value,
        "dates": return_dates,
        "returns": returns,
        "excluded_gap_end_dates": excluded_gap_end_dates,
        "quality_flags": flags,
    }


def sample_covariance(
    asset_ids: Sequence[str],
    returns: Sequence[Sequence[float]],
    *,
    minimum_observations: int = 60,
    maximum_observations: int = 252,
) -> dict[str, Any]:
    if list(asset_ids) != sorted(asset_ids) or len(set(asset_ids)) != len(asset_ids):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset identifiers must be unique and in canonical order.",
            affected_asset_ids=asset_ids,
            required={"asset_order": "ascending Unicode code-point order"},
            observed={"asset_ids": list(asset_ids)},
        )
    width = len(asset_ids)
    if width == 0 or any(len(row) != width for row in returns):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Return observations must be a rectangular matrix matching asset identifiers.",
            affected_asset_ids=asset_ids,
            required={"return_width": width},
            observed={"observation_count": len(returns)},
        )
    selected = list(returns[-maximum_observations:])
    count = len(selected)
    required_minimum = max(2, minimum_observations)
    if count < required_minimum:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "Insufficient aligned returns for sample risk statistics.",
            affected_asset_ids=asset_ids,
            required={"aligned_returns_minimum": required_minimum},
            observed={"aligned_returns": count},
        )
    if any(any(not math.isfinite(value) for value in row) for row in selected):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Returns must be finite.",
            affected_asset_ids=asset_ids,
            required={"returns": "finite numbers"},
            observed={"non_finite": True},
        )

    columns = [[row[column] for row in selected] for column in range(width)]
    means = [neumaier_sum(column) / count for column in columns]
    daily = [[0.0] * width for _ in range(width)]
    for row_index in range(width):
        for column_index in range(row_index, width):
            cross_products = (
                (x - means[row_index]) * (y - means[column_index])
                for x, y in zip(columns[row_index], columns[column_index], strict=True)
            )
            covariance = neumaier_sum(cross_products) / (count - 1)
            daily[row_index][column_index] = covariance
            daily[column_index][row_index] = covariance
    annual = [[252.0 * value for value in row] for row in daily]
    annual_volatility = [math.sqrt(max(annual[index][index], 0.0)) for index in range(width)]
    flags = {QualityFlag.LOW_SAMPLE} if 60 <= count <= 251 else set()
    return {
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "means_daily": means,
        "covariance_daily": daily,
        "covariance_annual": annual,
        "volatility_annual": annual_volatility,
        "observation_count": count,
        "quality_flags": ordered_quality_flags(flags),
    }


def correlation_from_covariance(
    asset_ids: Sequence[str], covariance_daily: Sequence[Sequence[float]]
) -> dict[str, Any]:
    width = len(asset_ids)
    if len(covariance_daily) != width or any(len(row) != width for row in covariance_daily):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Covariance matrix shape does not match asset identifiers.",
            affected_asset_ids=asset_ids,
            required={"matrix_size": width},
            observed={"matrix_rows": len(covariance_daily)},
        )
    standard_deviations = [
        math.sqrt(max(float(covariance_daily[index][index]), 0.0)) for index in range(width)
    ]
    degenerate = [
        asset_ids[index]
        for index, deviation in enumerate(standard_deviations)
        if deviation <= ZERO_VOLATILITY_THRESHOLD
    ]
    if degenerate:
        return unavailable(
            ReasonCode.DEGENERATE_CORRELATION,
            "Correlation is unavailable for zero-volatility assets.",
            affected_asset_ids=degenerate,
            required={"daily_standard_deviation_minimum_exclusive": ZERO_VOLATILITY_THRESHOLD},
            observed={"degenerate_asset_ids": degenerate},
        )
    correlation = [[0.0] * width for _ in range(width)]
    for row_index in range(width):
        for column_index in range(width):
            value = covariance_daily[row_index][column_index] / (
                standard_deviations[row_index] * standard_deviations[column_index]
            )
            if value > 1.0 and value - 1.0 <= 1e-12:
                value = 1.0
            elif value < -1.0 and -1.0 - value <= 1e-12:
                value = -1.0
            correlation[row_index][column_index] = value
    return {
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "correlation": correlation,
        "quality_flags": [],
    }
