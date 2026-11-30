"""Candidate observed metrics over an admitted sample; legacy APIs are unchanged."""

from __future__ import annotations

import math
from datetime import date, timedelta
from sys import float_info

from .clustering import behaviour_clusters
from .drawdown import drawdown_analysis, static_share_path
from .models import ReasonCode
from .statistics import correlation_from_covariance, sample_covariance, simple_returns
from .validation import (
    compensated_dot,
    neumaier_sum,
    unavailable,
    validate_square_matrix,
    validate_weight_vector,
)

OBSERVED_METRICS_VERSION = "pfl-observed-metrics/0.1.0-rc.1"


def _invalid(ids, message):
    return unavailable(ReasonCode.INVALID_INPUT, message, affected_asset_ids=ids)


def _is_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _covariance_error(ids, covariance):
    try:
        validate_square_matrix(ids, covariance)
    except ValueError as error:
        return str(error)
    size = len(ids)
    if any(covariance[i][i] < 0 for i in range(size)):
        return "Covariance diagonal cannot contain negative variances."
    sigma = [math.sqrt(covariance[i][i]) for i in range(size)]
    if any(sigma[i] == 0 and any(covariance[i]) for i in range(size)):
        return "Zero variance requires zero covariance with every asset."
    positive = [i for i in range(size) if sigma[i] > 0]
    unit = [[1.0 for _ in positive] for _ in positive]
    for a, i in enumerate(positive):
        for b in range(a + 1, len(positive)):
            j = positive[b]
            value = covariance[i][j] / min(sigma[i], sigma[j]) / max(sigma[i], sigma[j])
            if not math.isfinite(value) or abs(value) > 1 + 1e-12:
                return "Covariance implies a correlation outside [-1, 1]."
            unit[a][b] = unit[b][a] = value
    tolerance = 32 * float_info.epsilon * len(unit)
    for k in range(len(unit)):
        p = max(range(k, len(unit)), key=lambda i: unit[i][i])
        if p != k:
            unit[k], unit[p] = unit[p], unit[k]
            for row in unit:
                row[k], row[p] = row[p], row[k]
        diagonal = unit[k][k]
        if diagonal <= tolerance:
            if any(abs(value) > tolerance for row in unit[k:] for value in row[k:]):
                return "Covariance must be positive semidefinite."
            break
        for i in range(k + 1, len(unit)):
            factor = unit[i][k] / diagonal
            for j in range(i, len(unit)):
                unit[i][j] = unit[j][i] = unit[i][j] - factor * unit[k][j]
    return None


def _observed(value):
    return {"status": "OK", "value": value}


def observed_risk(ids, weights, covariance):
    def failed(risk, volatility=None):
        return {"volatility": risk if volatility is None else volatility,
                "marginal": risk, "component": risk, "percentage": risk,
                "diversification": risk, "risk": risk}

    try:
        validate_weight_vector(ids, weights)
    except ValueError as error:
        return failed(_invalid(ids, str(error)))
    error = _covariance_error(ids, covariance)
    if error:
        return failed(_invalid(ids, error))
    times_weights = [compensated_dot(row, weights) for row in covariance]
    raw_variance = compensated_dot(weights, times_weights)
    if not math.isfinite(raw_variance) or raw_variance < -1e-15:
        return failed(_invalid(ids, "Portfolio variance is outside the supported numeric range."))
    variance = max(0.0, raw_variance)
    sigma = math.sqrt(variance)
    volatility = _observed(sigma)
    if sigma <= 1e-15:
        return failed(unavailable(
            ReasonCode.ZERO_PORTFOLIO_VOLATILITY,
            "Normalized risk metrics require portfolio volatility above 1e-15.",
            affected_asset_ids=ids,
        ), volatility)
    marginal = [value / sigma for value in times_weights]
    component = [value * weight for value, weight in zip(marginal, weights, strict=True)]
    percentage = [value / sigma for value in component]
    diversification = neumaier_sum(
        weight * math.sqrt(covariance[i][i]) for i, weight in enumerate(weights)
    ) / sigma
    invalid = _invalid(ids, "Risk metric is outside the finite numeric range.")
    result = {
        "volatility": volatility,
        "marginal": _observed(marginal) if all(map(math.isfinite, marginal)) else invalid,
        "component": _observed(component) if all(map(math.isfinite, component)) else invalid,
        "percentage": _observed(percentage) if all(map(math.isfinite, percentage)) else invalid,
        "diversification": _observed(diversification) if math.isfinite(diversification) else invalid,
    }
    result["risk"] = ({
        "status": "OK", "covariance_times_weights": times_weights, "portfolio_variance": variance,
        "portfolio_volatility": sigma, "marginal_contribution": marginal,
        "component_contribution": component, "percentage_contribution": percentage,
        "diversification_ratio": diversification, "quality_flags": [],
    } if all(value["status"] == "OK" for value in result.values()) else invalid)
    return result


def observed_correlations(ids, covariance):
    error = _covariance_error(ids, covariance)
    if error:
        return _invalid(ids, error)
    sigma = [math.sqrt(covariance[i][i]) for i in range(len(ids))]
    matrix = [[None] * len(ids) for _ in ids]
    for i, left in enumerate(sigma):
        if left == 0:
            continue
        matrix[i][i] = 1.0
        for j in range(i + 1, len(ids)):
            right = sigma[j]
            if right == 0:
                continue
            value = covariance[i][j] / min(left, right) / max(left, right)
            matrix[i][j] = matrix[j][i] = max(-1.0, min(1.0, value))
    return {"status": "OK", "matrix": matrix,
            "undefined_asset_ids": [asset for asset, value in zip(ids, sigma, strict=True) if value == 0]}


def observed_covariance_stress(ids, weights, covariance, multipliers, convergence):
    try:
        validate_weight_vector(ids, weights)
    except ValueError as error:
        return _invalid(ids, str(error))
    if (len(multipliers) != len(ids) or any(not _is_number(x) or x < 0 for x in multipliers)
            or not _is_number(convergence) or not 0 <= convergence <= 1):
        return _invalid(ids, "Volatility stress inputs are invalid.")
    correlations = observed_correlations(ids, covariance)
    if correlations["status"] != "OK":
        return correlations
    sigma = [math.sqrt(covariance[i][i]) * multiplier for i, multiplier in enumerate(multipliers)]
    if any(not math.isfinite(value * value) or
           (covariance[i][i] > 0 and multipliers[i] > 0 and value * value == 0)
           for i, value in enumerate(sigma)):
        return _invalid(ids, "Stressed variances exceed the representable numeric range.")
    matrix = [[0.0] * len(ids) for _ in ids]
    stressed_correlation = [[None] * len(ids) for _ in ids]
    for i, left in enumerate(sigma):
        if left == 0:
            continue
        for j in range(i, len(ids)):
            original = correlations["matrix"][i][j]
            if sigma[j] == 0 or original is None:
                continue
            converged = 1.0 if i == j else (1 - convergence) * original + convergence
            stressed_correlation[i][j] = stressed_correlation[j][i] = converged
            matrix[i][j] = matrix[j][i] = left * converged * sigma[j]
    metrics = observed_risk(ids, weights, matrix)
    if metrics["volatility"]["status"] != "OK":
        return metrics["volatility"]
    return {"status": "OK", "stressed_covariance": matrix, "stressed_correlation": stressed_correlation,
            "stressed_asset_volatility": sigma, "stressed_portfolio_volatility": metrics["volatility"]["value"],
            "metrics": metrics}


def observed_drawdown(dates, wealth):
    legacy = drawdown_analysis(dates, wealth)
    if legacy["status"] != "OK":
        return legacy
    periods = legacy["underwater_periods"]
    minimum = legacy["maximum_drawdown"]
    selected = next((period for period in periods if abs(period["depth"] - minimum) <= 1e-12), None)
    common = {"status": "OK", "drawdown": legacy["drawdown"], "maximum_drawdown": minimum,
              "underwater_periods": periods}
    if selected is None:
        return {**common, "recovery_status": "NO_DRAWDOWN", "peak_date": None, "trough_date": None,
                "recovery_date": None, "time_to_trough": None, "recovery_time": None, "total_underwater": None}
    peak = dates.index(selected["originating_peak_date"])
    trough = dates.index(selected["trough_date"])
    recovered = selected["end_date"] is not None
    end = dates.index(selected["end_date"]) if recovered else len(dates) - 1

    def duration(start, finish):
        return {"calendar_days": (date.fromisoformat(dates[finish]) - date.fromisoformat(dates[start])).days,
                "observations": finish - start}

    return {**common, "recovery_status": "RECOVERED" if recovered else "NOT_RECOVERED_BY_AS_OF",
            "peak_date": dates[peak], "trough_date": dates[trough], "recovery_date": selected["end_date"],
            "time_to_trough": duration(peak, trough), "recovery_time": duration(trough, end) if recovered else None,
            "total_underwater": duration(peak, end)}


def daily_session_issue(dates, declarations):
    """Return the first admission category for an aligned, validated sample."""
    if not declarations:
        return "UNQUALIFIED_CALENDAR"
    closures = tuple(declarations[0].get("closed_dates", ()))
    if any(decl.get("frequency") != "DAILY" or decl.get("calendar") != "WEEKDAYS"
           or tuple(decl.get("closed_dates", ())) != closures for decl in declarations):
        return "UNQUALIFIED_CALENDAR"
    closed = {date.fromisoformat(day) for day in closures}
    observed = [date.fromisoformat(day) for day in dates]
    if any(day.weekday() >= 5 or day in closed for day in observed):
        return "UNEXPECTED_SESSION"
    one_day = timedelta(days=1)
    for start, end in zip(observed, observed[1:]):
        day = start + one_day
        while day < end:
            if day.weekday() < 5 and day not in closed:
                return "MISSING_SESSION"
            day += one_day
    return None


def observed_history(ids, weights, dates, values, declarations):
    """Read an already identity-, basis- and currency-qualified valuation grid.

    The supplied grid must include every date for every active asset, in canonical
    asset order. This candidate never intersects unequal grids or fills them.
    """
    try:
        validate_weight_vector(ids, weights)
    except ValueError as error:
        return _invalid(ids, str(error))
    if len(declarations) != len(ids) or len(values) != len(dates):
        return _invalid(ids, "A single rectangular daily grid and one declaration per active asset are required.")
    if any(len(row) != len(ids) or any(not _is_number(value) or value <= 0 for value in row)
           for row in values):
        return _invalid(ids, "The valuation grid must be rectangular with positive finite values.")

    dates = list(dates[-253:])
    values = values[-253:]
    returns = simple_returns(dates, values)
    path = static_share_path(ids, weights, dates, values, include_drawdown_summary=False)
    recovery = observed_drawdown(dates, path["wealth"]) if path["status"] == "OK" else path
    if returns["status"] != "OK":
        covariance = returns
    elif len(returns["returns"]) >= 60 and (issue := daily_session_issue(dates, declarations)) is not None:
        covariance = unavailable(
            ReasonCode.INVALID_INPUT, "The sample does not meet the declared daily session calendar.",
            affected_asset_ids=ids, observed={"frequency_issue": issue},
        )
    else:
        covariance = sample_covariance(ids, returns["returns"])
    if covariance["status"] == "OK":
        metrics = observed_risk(ids, weights, covariance["covariance_annual"])
        pairs = observed_correlations(ids, covariance["covariance_annual"])
        legacy_full_matrix = correlation_from_covariance(ids, covariance["covariance_daily"])
        groups = (behaviour_clusters(ids, weights, legacy_full_matrix["correlation"], observation_count=covariance["observation_count"])
                  if legacy_full_matrix["status"] == "OK" else legacy_full_matrix)
    else:
        metrics = pairs = groups = covariance
    return {"status": "OK", "contract": OBSERVED_METRICS_VERSION, "dates": dates, "returns": returns,
            "covariance": covariance, "metrics": metrics, "pairs": pairs, "groups": groups,
            "path": path, "recovery": recovery}
