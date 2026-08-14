"""Static-share paths and drawdown timing semantics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from typing import Any

from .models import ReasonCode, RecoveryStatus, Status
from .validation import enforce_finite_result, neumaier_sum, unavailable, validate_weight_vector

TROUGH_ABSOLUTE_TOLERANCE = 1e-12
PEAK_RELATIVE_TOLERANCE = 1e-12


def _near_peak(value: float, peak: float) -> bool:
    return abs(value - peak) <= PEAK_RELATIVE_TOLERANCE * abs(peak)


def drawdown_analysis(dates: Sequence[str], wealth: Sequence[float]) -> dict[str, Any]:
    if len(dates) != len(wealth) or len(dates) < 3:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "Drawdown analysis requires at least three aligned values.",
            required={"aligned_values_minimum": 3},
            observed={"aligned_values": len(wealth)},
        )
    try:
        parsed_dates = [date.fromisoformat(day) for day in dates]
    except ValueError:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Dates must use YYYY-MM-DD.",
            required={"date_format": "YYYY-MM-DD"},
            observed={"dates": list(dates)},
        )
    if any(parsed_dates[index] >= parsed_dates[index + 1] for index in range(len(dates) - 1)):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Dates must be strictly ascending.",
            required={"date_order": "strictly ascending"},
            observed={"dates": list(dates)},
        )
    if any(not math.isfinite(value) or value <= 0 for value in wealth):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Wealth values must be finite and positive.",
            required={"wealth": "finite number > 0"},
            observed={"invalid_wealth": True},
        )

    running_peaks: list[float] = []
    peak = wealth[0]
    for value in wealth:
        peak = max(peak, value)
        running_peaks.append(peak)
    drawdowns = [value / running_peak - 1.0 for value, running_peak in zip(wealth, running_peaks, strict=True)]
    minimum = min(drawdowns)
    trough_index = next(
        index
        for index, value in enumerate(drawdowns)
        if abs(value - minimum) <= TROUGH_ABSOLUTE_TOLERANCE
    )
    associated_peak = running_peaks[trough_index]
    peak_index = max(
        index
        for index in range(trough_index + 1)
        if _near_peak(wealth[index], associated_peak)
    )
    recovery_index = next(
        (
            index
            for index in range(trough_index + 1, len(wealth))
            if wealth[index] >= associated_peak * (1.0 - PEAK_RELATIVE_TOLERANCE)
        ),
        None,
    )

    periods: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(wealth):
        if wealth[cursor] >= running_peaks[cursor] * (1.0 - PEAK_RELATIVE_TOLERANCE):
            cursor += 1
            continue
        start_index = cursor
        originating_peak_value = running_peaks[start_index]
        originating_peak_index = max(
            index
            for index in range(start_index)
            if _near_peak(wealth[index], originating_peak_value)
        )
        end_index = next(
            (
                index
                for index in range(start_index + 1, len(wealth))
                if wealth[index] >= originating_peak_value * (1.0 - PEAK_RELATIVE_TOLERANCE)
            ),
            None,
        )
        terminal_index = end_index if end_index is not None else len(wealth) - 1
        local_minimum = min(drawdowns[start_index : terminal_index + 1])
        local_trough_index = next(
            index
            for index in range(start_index, terminal_index + 1)
            if abs(drawdowns[index] - local_minimum) <= TROUGH_ABSOLUTE_TOLERANCE
        )
        periods.append(
            {
                "originating_peak_date": dates[originating_peak_index],
                "start_date": dates[start_index],
                "trough_date": dates[local_trough_index],
                "end_date": dates[end_index] if end_index is not None else None,
                "depth": local_minimum,
                "underwater_calendar_days_from_start": (
                    parsed_dates[terminal_index] - parsed_dates[start_index]
                ).days,
                "underwater_observations_from_start": terminal_index - start_index,
            }
        )
        cursor = terminal_index + 1 if end_index is not None else len(wealth)

    result: dict[str, Any] = {
        "status": Status.OK.value,
        "drawdown": drawdowns,
        "maximum_drawdown": minimum,
        "peak_date": dates[peak_index],
        "trough_date": dates[trough_index],
        "time_to_trough_calendar_days": (parsed_dates[trough_index] - parsed_dates[peak_index]).days,
        "time_to_trough_observations": trough_index - peak_index,
        "recovery_status": (
            RecoveryStatus.RECOVERED.value
            if recovery_index is not None
            else RecoveryStatus.NOT_RECOVERED_BY_AS_OF.value
        ),
        "recovery_date": dates[recovery_index] if recovery_index is not None else None,
        "underwater_periods": periods,
        "quality_flags": [],
    }
    if recovery_index is not None:
        result["recovery_time_calendar_days"] = (
            parsed_dates[recovery_index] - parsed_dates[trough_index]
        ).days
        result["recovery_time_observations"] = recovery_index - trough_index
    else:
        result["duration_so_far_calendar_days"] = (
            parsed_dates[-1] - parsed_dates[trough_index]
        ).days
        result["duration_so_far_observations"] = len(wealth) - 1 - trough_index
    return enforce_finite_result(result)


def static_share_path(
    asset_ids: Sequence[str],
    normalized_weights: Sequence[float],
    dates: Sequence[str],
    values: Sequence[Sequence[float]],
    *,
    include_drawdown_summary: bool = True,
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
    if len(dates) != len(values) or len(dates) < 2 or any(len(row) != len(asset_ids) for row in values):
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            "Static-share paths require at least two aligned rectangular value rows.",
            affected_asset_ids=asset_ids,
            required={"aligned_values_minimum": 2, "value_width": len(asset_ids)},
            observed={"aligned_values": len(values)},
        )
    try:
        parsed_dates = [date.fromisoformat(day) for day in dates]
    except ValueError:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Dates must use YYYY-MM-DD.",
            affected_asset_ids=asset_ids,
            required={"date_format": "YYYY-MM-DD"},
            observed={"dates": list(dates)},
        )
    if any(parsed_dates[index] >= parsed_dates[index + 1] for index in range(len(dates) - 1)):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Dates must be strictly ascending.",
            affected_asset_ids=asset_ids,
            required={"date_order": "strictly ascending"},
            observed={"dates": list(dates)},
        )
    if any(any(not math.isfinite(value) or value <= 0 for value in row) for row in values):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Static-share values must be finite and positive.",
            affected_asset_ids=asset_ids,
            required={"values": "finite numbers > 0"},
            observed={"invalid_values": True},
        )
    quantities = [
        weight / initial
        for weight, initial in zip(normalized_weights, values[0], strict=True)
    ]
    wealth = [
        neumaier_sum(quantity * value for quantity, value in zip(quantities, row, strict=True))
        for row in values
    ]
    if any(not math.isfinite(value) or value <= 0 for value in quantities + wealth):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Static-share arithmetic produced a non-finite or non-positive value.",
            affected_asset_ids=asset_ids,
            required={"path_values": "finite numbers > 0"},
            observed={"arithmetic_overflow_or_underflow": True},
        )
    period_returns = [wealth[index] / wealth[index - 1] - 1.0 for index in range(1, len(wealth))]
    result: dict[str, Any] = {
        "status": Status.OK.value,
        "quantities": quantities,
        "wealth": wealth,
        "period_returns": period_returns,
        "total_return": wealth[-1] - 1.0,
    }
    if include_drawdown_summary and len(wealth) >= 3:
        drawdown = drawdown_analysis(dates, wealth)
        result.update(
            {
                "maximum_drawdown": drawdown["maximum_drawdown"],
                "peak_date": drawdown["peak_date"],
                "trough_date": drawdown["trough_date"],
                "recovery_date": drawdown["recovery_date"],
            }
        )
    result["quality_flags"] = []
    return enforce_finite_result(result, affected_asset_ids=asset_ids)
