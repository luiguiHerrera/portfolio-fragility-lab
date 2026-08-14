"""Return alignment and deterministic sample statistics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from .models import (
    AssetSeries,
    CoverageMetadata,
    FxSeries,
    ProxyConsent,
    QualityFlag,
    ReasonCode,
    ReturnBasis,
    Status,
    ordered_quality_flags,
)
from .validation import (
    enforce_finite_result,
    is_iso_4217,
    neumaier_sum,
    unavailable,
    validate_square_matrix,
)

ZERO_VOLATILITY_THRESHOLD = 1e-15


@dataclass(frozen=True, slots=True)
class _SeriesBinding:
    requested_asset_id: str
    series: AssetSeries
    proxy_consent: ProxyConsent | None = None


def _valid_proxy_consent_shape(consent: object) -> bool:
    if not isinstance(consent, ProxyConsent):
        return False
    required_text = (
        consent.asset_id,
        consent.episode_id,
        consent.proxy_asset_id,
        consent.proxy_name,
        consent.source,
        consent.provenance,
        consent.mapping_rationale,
        consent.visible_limitation,
    )
    return (
        all(isinstance(value, str) and value.strip() for value in required_text)
        and isinstance(consent.affected_dates, tuple)
        and len(consent.affected_dates) == 2
        and all(isinstance(day, date) for day in consent.affected_dates)
        and consent.affected_dates[0] <= consent.affected_dates[1]
        and isinstance(consent.return_basis, ReturnBasis)
        and isinstance(consent.session_only, bool)
    )


def _validate_series_binding(
    binding: object,
    *,
    episode_id: str | None = None,
    affected_dates: tuple[date, date] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(binding, _SeriesBinding) or not isinstance(
        binding.series, AssetSeries
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Series bindings must be created by the canonical identity boundary.",
            required={"binding_validation": "canonical"},
            observed={"malformed_binding": True},
        ), None
    requested_asset_id = binding.requested_asset_id
    series = binding.series
    if not isinstance(requested_asset_id, str) or not requested_asset_id:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Requested asset identifiers must be non-empty strings.",
            required={"requested_asset_id": "non-empty string"},
            observed={"invalid_requested_asset_id": True},
        ), None
    if not isinstance(series.asset_id, str) or not series.asset_id:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Supplied series identifiers must be non-empty strings.",
            affected_asset_ids=[requested_asset_id],
            required={"series_asset_id": "non-empty string"},
            observed={"invalid_series_asset_id": True},
        ), None
    if not isinstance(series.coverage, CoverageMetadata) or not isinstance(
        series.return_basis, ReturnBasis
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Supplied series must contain typed coverage and return-basis metadata.",
            affected_asset_ids=[requested_asset_id],
            required={
                "coverage_type": "CoverageMetadata",
                "return_basis_type": "ReturnBasis",
            },
            observed={"malformed_series_metadata": True},
        ), None
    consent = binding.proxy_consent
    if consent is None:
        if series.asset_id == requested_asset_id:
            return None, None
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Supplied series identity does not match the requested asset.",
            affected_asset_ids=[requested_asset_id],
            required={
                "requested_asset_id": requested_asset_id,
                "series_asset_id": requested_asset_id,
            },
            observed={"series_asset_id": series.asset_id, "proxy_consent": False},
        ), None
    valid_proxy = (
        _valid_proxy_consent_shape(consent)
        and episode_id is not None
        and affected_dates is not None
        and consent.asset_id == requested_asset_id
        and consent.proxy_asset_id == series.asset_id
        and consent.proxy_asset_id != requested_asset_id
        and consent.episode_id == episode_id
        and consent.affected_dates == affected_dates
        and consent.session_only is True
        and consent.source == series.coverage.source
        and consent.provenance == series.coverage.provenance
        and consent.return_basis == series.return_basis
    )
    if not valid_proxy:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Proxy identity, consent, context, provenance, and basis must match exactly.",
            affected_asset_ids=[requested_asset_id],
            required={
                "requested_asset_id": requested_asset_id,
                "proxy_asset_id": series.asset_id,
                "episode_id": episode_id,
                "affected_dates": [day.isoformat() for day in affected_dates]
                if affected_dates is not None
                else None,
                "session_only": True,
                "source": series.coverage.source,
                "provenance": series.coverage.provenance,
                "return_basis": series.return_basis.value,
                "proxy_metadata": "non-empty",
            },
            observed={
                "proxy_binding_match": False,
                "consent_requested_asset_id": getattr(consent, "asset_id", None),
                "consent_proxy_asset_id": getattr(consent, "proxy_asset_id", None),
                "proxy_series_asset_id": series.asset_id,
            },
        ), None
    return None, {
        "asset_id": requested_asset_id,
        "proxy_asset_id": consent.proxy_asset_id,
        "proxy_name": consent.proxy_name,
        "source": consent.source,
        "provenance": consent.provenance,
        "return_basis": consent.return_basis.value,
        "currency": series.currency,
        "mapping_rationale": consent.mapping_rationale,
        "affected_dates": [day.isoformat() for day in consent.affected_dates],
        "visible_limitation": consent.visible_limitation,
        "consent_scope": "SESSION_ONLY_PER_ASSET_EPISODE_MAPPING",
    }


def _canonical_observations(
    asset_id: str, observations: Sequence[Any]
) -> tuple[dict[date, float] | None, dict[str, Any] | None]:
    values: dict[date, float] = {}
    for observation in observations:
        try:
            raw_value = observation.value
            observation_date = observation.date
            value = float(raw_value)
        except (AttributeError, TypeError, ValueError):
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                f"{asset_id} contains a malformed observation.",
                affected_asset_ids=[asset_id],
                required={"observation": "dated finite number > 0"},
                observed={"malformed_observation": True},
            )
        if (
            isinstance(raw_value, bool)
            or not isinstance(observation_date, date)
            or not math.isfinite(value)
            or value <= 0
        ):
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                f"{asset_id} contains a non-positive or non-finite observation.",
                affected_asset_ids=[asset_id],
                required={"observation_value": "finite number > 0"},
                observed={
                    "date": (
                        observation_date.isoformat()
                        if isinstance(observation_date, date)
                        else str(observation_date)
                    ),
                    "value": value,
                },
            )
        previous = values.get(observation_date)
        if previous is not None and previous != value:
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                f"{asset_id} contains conflicting duplicate observations.",
                affected_asset_ids=[asset_id],
                required={"duplicate_values": "identical"},
                observed={"date": observation_date.isoformat()},
            )
        values[observation_date] = value
    return values, None


def align_asset_series(
    series: Sequence[AssetSeries],
    reporting_currency: str,
    *,
    fx_series: Sequence[FxSeries] = (),
    price_only_opt_in_asset_ids: Sequence[str] = (),
) -> dict[str, Any]:
    if any(not isinstance(item, AssetSeries) for item in series):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Alignment accepts only identity-bearing AssetSeries objects.",
            required={"series_type": "AssetSeries"},
            observed={"malformed_series_object": True},
        )
    return _align_series_bindings(
        [_SeriesBinding(item.asset_id, item) for item in series],
        reporting_currency,
        fx_series=fx_series,
        price_only_opt_in_asset_ids=price_only_opt_in_asset_ids,
    )


def _align_series_bindings(
    bindings: Sequence[_SeriesBinding],
    reporting_currency: str,
    *,
    episode_id: str | None = None,
    affected_dates: tuple[date, date] | None = None,
    fx_series: Sequence[FxSeries] = (),
    price_only_opt_in_asset_ids: Sequence[str] = (),
) -> dict[str, Any]:
    if not is_iso_4217(reporting_currency):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Reporting currency must be an ISO-4217 code.",
            required={"reporting_currency": "ISO-4217 code"},
            observed={"reporting_currency": reporting_currency},
        )
    if not bindings:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "At least one asset series is required.",
            required={"asset_series_minimum": 1},
            observed={"asset_series_count": 0},
        )

    if any(
        not isinstance(item, _SeriesBinding) or not isinstance(item.series, AssetSeries)
        for item in bindings
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Series bindings must be created by the canonical identity boundary.",
            required={"binding_validation": "canonical"},
            observed={"malformed_binding": True},
        )
    requested_asset_ids = [item.requested_asset_id for item in bindings]
    if any(
        not isinstance(requested_asset_id, str) or not requested_asset_id
        for requested_asset_id in requested_asset_ids
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Requested asset identifiers must be non-empty strings.",
            required={"requested_asset_id": "non-empty string"},
            observed={"invalid_requested_asset_id": True},
        )
    ordered = sorted(bindings, key=lambda item: item.requested_asset_id)
    asset_ids = [item.requested_asset_id for item in ordered]
    if len(set(asset_ids)) != len(asset_ids):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset series identifiers must be unique.",
            affected_asset_ids=asset_ids,
            required={"asset_id": "unique"},
            observed={"asset_ids": asset_ids},
        )
    series_asset_ids = [item.series.asset_id for item in ordered]
    if any(
        not isinstance(series_asset_id, str) or not series_asset_id
        for series_asset_id in series_asset_ids
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Supplied series identifiers must be non-empty strings.",
            affected_asset_ids=asset_ids,
            required={"series_asset_id": "non-empty string"},
            observed={"invalid_series_asset_id": True},
        )
    if len(set(series_asset_ids)) != len(series_asset_ids):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "One supplied series identity cannot represent multiple requested assets.",
            affected_asset_ids=asset_ids,
            required={"series_asset_id": "unique per requested asset"},
            observed={"duplicate_series_asset_ids": True},
        )
    proxy_metadata: list[dict[str, Any]] = []
    binding_flags: set[QualityFlag] = set()
    for binding in ordered:
        binding_error, metadata = _validate_series_binding(
            binding,
            episode_id=episode_id,
            affected_dates=affected_dates,
        )
        if binding_error is not None:
            return binding_error
        if metadata is not None:
            proxy_metadata.append(metadata)
            binding_flags.add(QualityFlag.USES_PROXY)
    invalid_currency_assets = [
        item.requested_asset_id
        for item in ordered
        if not is_iso_4217(item.series.currency)
    ]
    if invalid_currency_assets:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset currencies must be ISO-4217 codes.",
            affected_asset_ids=invalid_currency_assets,
            required={"currency": "ISO-4217 code"},
            observed={"invalid_currency_asset_ids": invalid_currency_assets},
        )
    incomplete_provenance_assets = [
        item.requested_asset_id
        for item in ordered
        if not isinstance(item.series.coverage.source, str)
        or not item.series.coverage.source.strip()
        or not isinstance(item.series.coverage.provenance, str)
        or not item.series.coverage.provenance.strip()
    ]
    if incomplete_provenance_assets:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset series require non-empty source and provenance metadata.",
            affected_asset_ids=incomplete_provenance_assets,
            required={"source": "non-empty", "provenance": "non-empty"},
            observed={"incomplete_asset_ids": incomplete_provenance_assets},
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
        item.requested_asset_id
        for item in ordered
        if item.series.return_basis == ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED
    }
    unadjusted = [
        item.requested_asset_id
        for item in ordered
        if item.series.return_basis == ReturnBasis.UNADJUSTED_PRICE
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
        if (
            not is_iso_4217(item.reporting_currency)
            or not is_iso_4217(item.local_currency)
            or not isinstance(item.provenance, str)
            or not item.provenance.strip()
        ):
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "FX series require ISO-4217 currencies and non-empty provenance.",
                required={"currencies": "ISO-4217", "provenance": "non-empty"},
                observed={
                    "reporting_currency": item.reporting_currency,
                    "local_currency": item.local_currency,
                },
            )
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
    for binding in ordered:
        requested_asset_id = binding.requested_asset_id
        item = binding.series
        local_values, error = _canonical_observations(requested_asset_id, item.observations)
        if error:
            return error
        assert local_values is not None
        if item.currency == reporting_currency:
            converted[requested_asset_id] = local_values
            continue
        fx = fx_lookup.get((reporting_currency, item.currency))
        if fx is None:
            return unavailable(
                ReasonCode.FX_UNAVAILABLE,
                f"FX history is unavailable for {item.currency} to {reporting_currency}.",
                affected_asset_ids=[requested_asset_id],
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
                affected_asset_ids=[requested_asset_id],
                required={"fx_on_each_local_valuation_date": True},
                observed={"missing_fx_dates": [day.isoformat() for day in missing_fx_dates]},
            )
        converted[requested_asset_id] = {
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

    flags: set[QualityFlag] = set(binding_flags)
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
                "asset_id": item.requested_asset_id,
                "series_asset_id": item.series.asset_id,
                "source": item.series.coverage.source,
                "provenance": item.series.coverage.provenance,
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
                asset.series.currency == item.local_currency
                and item.reporting_currency == reporting_currency
                for asset in ordered
            )
        ],
    }
    return enforce_finite_result({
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
        "proxy_metadata": proxy_metadata,
        "quality_flags": ordered_quality_flags(flags),
    }, affected_asset_ids=asset_ids)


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
    try:
        parsed_dates = [date.fromisoformat(day) for day in dates]
    except (TypeError, ValueError):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Dates must use YYYY-MM-DD.",
            required={"date_format": "YYYY-MM-DD"},
            observed={"dates": list(dates)},
        )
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
            if (
                isinstance(previous, bool)
                or isinstance(current, bool)
                or not math.isfinite(previous)
                or not math.isfinite(current)
                or previous <= 0
                or current <= 0
            ):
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
    return enforce_finite_result({
        "status": Status.OK.value,
        "dates": return_dates,
        "returns": returns,
        "excluded_gap_end_dates": excluded_gap_end_dates,
        "quality_flags": flags,
    })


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
    if any(
        any(isinstance(value, bool) or not math.isfinite(value) for value in row)
        for row in selected
    ):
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
    return enforce_finite_result({
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "means_daily": means,
        "covariance_daily": daily,
        "covariance_annual": annual,
        "volatility_annual": annual_volatility,
        "observation_count": count,
        "quality_flags": ordered_quality_flags(flags),
    }, affected_asset_ids=asset_ids)


def correlation_from_covariance(
    asset_ids: Sequence[str], covariance_daily: Sequence[Sequence[float]]
) -> dict[str, Any]:
    width = len(asset_ids)
    if (
        any(not isinstance(asset_id, str) or not asset_id for asset_id in asset_ids)
        or list(asset_ids) != sorted(asset_ids)
        or len(set(asset_ids)) != len(asset_ids)
        or not asset_ids
    ):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Asset identifiers must be unique and in canonical order.",
            affected_asset_ids=asset_ids,
            required={"asset_order": "ascending Unicode code-point order"},
            observed={"asset_ids": list(asset_ids)},
        )
    try:
        validate_square_matrix(asset_ids, covariance_daily)
    except ValueError as error:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            str(error),
            affected_asset_ids=asset_ids,
            required={"covariance": "finite symmetric square matrix"},
            observed={"matrix_rows": len(covariance_daily)},
        )
    negative_variances = [
        asset_ids[index]
        for index in range(width)
        if covariance_daily[index][index] < -1e-15
    ]
    if negative_variances:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Covariance diagonal contains a materially negative variance.",
            affected_asset_ids=negative_variances,
            required={"variance_minimum": -1e-15},
            observed={"negative_variance_asset_ids": negative_variances},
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
        correlation[row_index][row_index] = 1.0
        for column_index in range(row_index + 1, width):
            value = covariance_daily[row_index][column_index] / (
                standard_deviations[row_index] * standard_deviations[column_index]
            )
            if value > 1.0 + 1e-12 or value < -1.0 - 1e-12:
                return unavailable(
                    ReasonCode.INVALID_INPUT,
                    "Covariance implies a correlation outside [-1, 1].",
                    affected_asset_ids=[asset_ids[row_index], asset_ids[column_index]],
                    required={"correlation_range": [-1, 1]},
                    observed={"materially_out_of_range": True},
                )
            if value > 1.0 and value - 1.0 <= 1e-12:
                value = 1.0
            elif value < -1.0 and -1.0 - value <= 1e-12:
                value = -1.0
            correlation[row_index][column_index] = value
            correlation[column_index][row_index] = value
    return enforce_finite_result({
        "status": Status.OK.value,
        "asset_ids": list(asset_ids),
        "correlation": correlation,
        "quality_flags": [],
    }, affected_asset_ids=asset_ids)
