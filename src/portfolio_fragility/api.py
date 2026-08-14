"""Small local-first public API over the normative quantitative engine."""

from __future__ import annotations

from typing import Any

from .clustering import behaviour_clusters
from .concentration import concentration_metrics
from .drawdown import drawdown_analysis, static_share_path
from .inputs import PortfolioInputError, load_fx, load_history, load_portfolio, load_shocks
from .models import PortfolioHolding, PortfolioInput, ReasonCode, ReturnBasis, Status
from .replay import historical_replay
from .result import AnalysisResult, finish_result, result_payload, unavailable_section
from .risk import portfolio_risk
from .statistics import align_asset_series, correlation_from_covariance, sample_covariance, simple_returns
from .stress import HYPOTHETICAL_DISCLOSURE, direct_stress
from .validation import is_iso_4217, normalize_weights, unavailable


def _reporting_currency(snapshot: Any, supplied: str | None) -> str:
    embedded = snapshot.reporting_currency
    if supplied is not None and type(supplied) is not str:
        raise PortfolioInputError("reporting_currency must be a plain string.")
    if embedded is not None and supplied is not None and embedded != supplied:
        raise PortfolioInputError(
            f"reporting_currency mismatch: portfolio declares {embedded!r}, argument declares {supplied!r}."
        )
    value = supplied or embedded
    if value is None:
        raise PortfolioInputError("reporting_currency is required; no implicit currency is used.")
    if not is_iso_4217(value):
        raise PortfolioInputError("reporting_currency must be an uppercase ISO-4217 code.")
    return value


def _normalized_portfolio(source: Any, reporting_currency: str | None) -> tuple[Any, str, dict[str, Any]]:
    snapshot = load_portfolio(source)
    currency = _reporting_currency(snapshot, reporting_currency)
    normalized = normalize_weights((row["asset"], row["weight"]) for row in snapshot.rows)
    return snapshot, currency, normalized


def _portfolio_section(snapshot: Any, currency: str, normalized: dict[str, Any]) -> dict[str, Any]:
    if normalized["status"] != Status.OK.value:
        return normalized
    rows_by_asset = {row["asset"]: row for row in snapshot.rows}
    return {
        "status": "OK",
        "reporting_currency": currency,
        "asset_ids": normalized["asset_ids"],
        "holdings": [
            {
                "asset": asset,
                "raw_weight": rows_by_asset[asset]["weight"],
                "normalized_weight": weight,
                **{
                    key: rows_by_asset[asset][key]
                    for key in ("currency", "return_basis", "bucket")
                    if key in rows_by_asset[asset]
                },
            }
            for asset, weight in zip(
                normalized["asset_ids"], normalized["normalized_weights"], strict=True
            )
        ],
        "raw_weight_total": normalized["raw_weight_total"],
        "normalization_applied": normalized["normalization_applied"],
        "quality_flags": normalized["quality_flags"],
    }


def _history_unavailable(message: str = "No local history was supplied.") -> dict[str, Any]:
    return unavailable_section("DATA_NOT_SUPPLIED", message)


def _base(operation: str, snapshot: Any, currency: str, normalized: dict[str, Any]) -> dict[str, Any]:
    payload = result_payload(operation, status=normalized["status"])
    payload["portfolio"] = _portfolio_section(snapshot, currency, normalized)
    if normalized["status"] == "OK":
        payload["concentration"] = concentration_metrics(
            normalized["asset_ids"], normalized["normalized_weights"], top_n=(1, 3, 5)
        )
    else:
        payload["concentration"] = normalized
    return payload


def _history_series_for_assets(history: Any, asset_ids: list[str]) -> dict[str, Any]:
    supplied = load_history(history)
    missing = sorted(set(asset_ids) - set(supplied))
    extra = sorted(set(supplied) - set(asset_ids))
    if missing:
        raise PortfolioInputError("History is missing portfolio assets: " + ", ".join(missing))
    if extra:
        raise PortfolioInputError("History contains assets outside the portfolio: " + ", ".join(extra))
    return supplied


def _verify_declared_history_metadata(snapshot: Any, history: dict[str, Any]) -> None:
    for row in snapshot.rows:
        series = history[row["asset"]]
        if "currency" in row and row["currency"] != series.currency:
            raise PortfolioInputError(
                f"Declared currency {row['currency']!r} does not match history currency "
                f"{series.currency!r} for {row['asset']}."
            )
        if "return_basis" in row and row["return_basis"] != series.return_basis.value:
            raise PortfolioInputError(
                f"Declared return_basis {row['return_basis']!r} does not match history "
                f"return_basis {series.return_basis.value!r} for {row['asset']}."
            )


def _append_warnings(payload: dict[str, Any], *sections: dict[str, Any]) -> None:
    warnings = payload["availability"]["warnings"]
    for section in sections:
        for limitation in section.get("limitations", []):
            if limitation not in warnings:
                warnings.append(limitation)
        for flag in section.get("quality_flags", []):
            message = f"Quality flag: {flag}"
            if message not in warnings:
                warnings.append(message)


def _price_only_consent_error(value: Any) -> dict[str, Any] | None:
    if type(value) not in (tuple, list):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Price-only consent must be supplied as a tuple or list of asset identifiers.",
            required={"price_only_opt_in_asset_ids": "tuple or list of strings"},
            observed={"container_type": type(value).__name__},
        )
    invalid_item_indices = [
        index for index, asset_id in enumerate(value) if type(asset_id) is not str
    ]
    if invalid_item_indices:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Price-only consent identifiers must be plain strings.",
            required={"price_only_opt_in_asset_ids": "tuple or list of strings"},
            observed={
                "container_type": type(value).__name__,
                "invalid_item_indices": invalid_item_indices,
            },
        )
    return None


def analyze(
    portfolio: Any,
    *,
    reporting_currency: str | None = None,
    history: Any | None = None,
    fx: Any | None = None,
    price_only_opt_in_asset_ids: tuple[str, ...] = (),
) -> AnalysisResult:
    """Analyze supplied local portfolio data without network access."""
    snapshot, currency, normalized = _normalized_portfolio(portfolio, reporting_currency)
    payload = _base("analyze", snapshot, currency, normalized)
    if normalized["status"] != "OK":
        return finish_result(payload)
    consent_error = _price_only_consent_error(price_only_opt_in_asset_ids)
    if consent_error is not None:
        for name in ("risk", "clusters", "drawdown"):
            payload[name] = consent_error.copy()
        return finish_result(payload)
    if history is None:
        unavailable = _history_unavailable()
        for name in ("risk", "clusters", "drawdown"):
            payload[name] = unavailable.copy()
        return finish_result(payload)

    supplied = _history_series_for_assets(history, normalized["asset_ids"])
    _verify_declared_history_metadata(snapshot, supplied)
    aligned = align_asset_series(
        tuple(supplied[asset] for asset in normalized["asset_ids"]),
        currency,
        fx_series=load_fx(fx),
        price_only_opt_in_asset_ids=price_only_opt_in_asset_ids,
    )
    if aligned["status"] != "OK":
        for name in ("risk", "clusters", "drawdown"):
            payload[name] = aligned
        return finish_result(payload)

    payload["portfolio"]["history"] = {
        "status": "OK",
        "date_range": [aligned["dates"][0], aligned["dates"][-1]],
        "observation_count": len(aligned["dates"]),
        "reporting_currency": aligned["reporting_currency"],
        "return_basis": aligned["return_basis"],
        "provenance": aligned["provenance"],
        "limitations": aligned["limitations"],
        "quality_flags": aligned["quality_flags"],
    }
    returns = simple_returns(aligned["dates"], aligned["values"])
    covariance = (
        sample_covariance(normalized["asset_ids"], returns["returns"])
        if returns["status"] == "OK"
        else returns
    )
    correlation = (
        correlation_from_covariance(normalized["asset_ids"], covariance["covariance_daily"])
        if covariance["status"] == "OK"
        else covariance
    )
    if covariance["status"] == "OK" and correlation["status"] == "OK":
        risk = portfolio_risk(
            normalized["asset_ids"], normalized["normalized_weights"], covariance["covariance_annual"]
        )
        if risk["status"] == "OK":
            payload["risk"] = {
                **risk,
                "asset_ids": normalized["asset_ids"],
                "observation_count": covariance["observation_count"],
                "sample_dates": returns["dates"][-covariance["observation_count"] :],
                "annual_covariance": covariance["covariance_annual"],
                "annual_volatility": covariance["volatility_annual"],
                "correlation": correlation["correlation"],
                "means_daily": covariance["means_daily"],
                "quality_flags": sorted(
                    set(aligned["quality_flags"] + returns["quality_flags"] + covariance["quality_flags"])
                ),
            }
        else:
            payload["risk"] = risk
        payload["clusters"] = behaviour_clusters(
            normalized["asset_ids"],
            normalized["normalized_weights"],
            correlation["correlation"],
            observation_count=covariance["observation_count"],
        )
    else:
        payload["risk"] = covariance if covariance["status"] != "OK" else correlation
        payload["clusters"] = correlation if correlation["status"] != "OK" else covariance

    path = static_share_path(
        normalized["asset_ids"], normalized["normalized_weights"], aligned["dates"], aligned["values"],
        include_drawdown_summary=False,
    )
    if path["status"] == "OK" and len(aligned["dates"]) >= 3:
        detail = drawdown_analysis(aligned["dates"], path["wealth"])
        payload["drawdown"] = {
            "status": detail["status"],
            "dates": aligned["dates"],
            "wealth": path["wealth"],
            "period_returns": path["period_returns"],
            "total_return": path["total_return"],
            "analysis": detail,
            "quality_flags": sorted(set(aligned["quality_flags"])),
        }
    else:
        payload["drawdown"] = path
    _append_warnings(payload, aligned, returns, covariance, payload["risk"], payload["clusters"])
    return finish_result(payload)


def stress(
    portfolio: Any,
    shocks: Any,
    *,
    reporting_currency: str | None = None,
) -> AnalysisResult:
    """Apply explicit per-asset hypothetical arithmetic shocks."""
    snapshot, currency, normalized = _normalized_portfolio(portfolio, reporting_currency)
    payload = _base("stress", snapshot, currency, normalized)
    if normalized["status"] != "OK":
        payload["stress"] = normalized
        return finish_result(payload)
    supplied_shocks = load_shocks(shocks)
    unknown = sorted(set(supplied_shocks) - set(normalized["asset_ids"]))
    missing = sorted(set(normalized["asset_ids"]) - set(supplied_shocks))
    if unknown or missing:
        details = []
        if unknown:
            details.append("unknown: " + ", ".join(unknown))
        if missing:
            details.append("missing: " + ", ".join(missing))
        raise PortfolioInputError("Shocks must specify exactly every portfolio asset (" + "; ".join(details) + ").")
    shock_vector = [supplied_shocks[asset] for asset in normalized["asset_ids"]]
    result = direct_stress(normalized["asset_ids"], normalized["normalized_weights"], shock_vector)
    payload["stress"] = {
        **result,
        "semantics": "HYPOTHETICAL_STRESS",
        "asset_ids": normalized["asset_ids"],
        "resolved_direct_shocks": shock_vector,
        "required_disclosure": HYPOTHETICAL_DISCLOSURE,
    }
    payload["status"] = result["status"]
    payload["availability"]["warnings"].append(HYPOTHETICAL_DISCLOSURE)
    return finish_result(payload)


def _portfolio_for_replay(snapshot: Any, currency: str, history: dict[str, Any]) -> PortfolioInput:
    holdings: list[PortfolioHolding] = []
    for row in snapshot.rows:
        series = history[row["asset"]]
        declared_currency = row.get("currency", series.currency)
        declared_basis_raw = row.get("return_basis", series.return_basis.value)
        try:
            declared_basis = ReturnBasis(declared_basis_raw)
        except ValueError as error:
            raise PortfolioInputError(f"Invalid portfolio return_basis {declared_basis_raw!r}.") from error
        holdings.append(
            PortfolioHolding(
                row["asset"],
                row["weight"],
                declared_currency,
                declared_basis,
                row.get("bucket", "OTHER"),
            )
        )
    return PortfolioInput(tuple(holdings), currency)


def replay(
    portfolio: Any,
    history: Any,
    episode_id: str,
    *,
    reporting_currency: str | None = None,
    fx: Any | None = None,
    price_only_opt_in_asset_ids: tuple[str, ...] = (),
) -> AnalysisResult:
    """Replay a frozen historical window using supplied local series only."""
    snapshot, currency, normalized = _normalized_portfolio(portfolio, reporting_currency)
    payload = _base("replay", snapshot, currency, normalized)
    if normalized["status"] != "OK":
        payload["replay"] = normalized
        return finish_result(payload)
    supplied = _history_series_for_assets(history, normalized["asset_ids"])
    _verify_declared_history_metadata(snapshot, supplied)
    engine_portfolio = _portfolio_for_replay(snapshot, currency, supplied)
    result = historical_replay(
        engine_portfolio,
        supplied,
        episode_id,
        fx_series=load_fx(fx),
        price_only_opt_in_asset_ids=price_only_opt_in_asset_ids,
    )
    payload["replay"] = result
    payload["status"] = result["status"]
    _append_warnings(payload, result)
    return finish_result(payload)


def validate(
    portfolio: Any,
    *,
    reporting_currency: str | None = None,
    history: Any | None = None,
    fx: Any | None = None,
    price_only_opt_in_asset_ids: tuple[str, ...] = (),
) -> AnalysisResult:
    """Validate local files and canonical data alignment without requiring risk availability."""
    result = analyze(
        portfolio,
        reporting_currency=reporting_currency,
        history=history,
        fx=fx,
        price_only_opt_in_asset_ids=price_only_opt_in_asset_ids,
    )
    payload = result.to_dict()
    payload["operation"] = "validate"
    portfolio_state = payload["portfolio"]
    history_state = payload["portfolio"].get("history", {"status": "NOT_SUPPLIED"})
    structural_failure = next(
        (
            payload[name]
            for name in ("risk", "clusters", "drawdown")
            if payload[name].get("reason_code") == ReasonCode.INVALID_INPUT.value
        ),
        None,
    )
    if portfolio_state["status"] != "OK":
        failure = portfolio_state
        payload["validation"] = {
            "status": failure["status"],
            "portfolio": "INVALID",
            "history": "NOT_VALIDATED" if history is not None else "NOT_SUPPLIED",
            "reason_code": failure.get("reason_code", "INVALID_INPUT"),
            "message": failure.get("message", "Portfolio input is invalid."),
        }
        payload["status"] = failure["status"]
    elif structural_failure is not None:
        payload["validation"] = {
            "status": structural_failure["status"],
            "portfolio": "VALID",
            "history": "INVALID" if history is not None else history_state["status"],
            "reason_code": structural_failure["reason_code"],
            "message": structural_failure["message"],
        }
        payload["status"] = structural_failure["status"]
    elif history is not None and history_state["status"] != "OK":
        failure = payload["risk"]
        payload["validation"] = {
            "status": "UNAVAILABLE",
            "portfolio": "VALID",
            "history": "INVALID",
            "reason_code": failure.get("reason_code", "INVALID_INPUT"),
            "message": failure.get("message", "History could not be aligned."),
        }
        payload["status"] = "UNAVAILABLE"
    else:
        payload["validation"] = {
            "status": "OK",
            "portfolio": "VALID",
            "history": history_state["status"],
        }
        payload["status"] = "OK"
    return AnalysisResult(payload)
