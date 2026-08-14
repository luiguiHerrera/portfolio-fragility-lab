"""Versioned historical replay over supplied, provider-independent series."""

from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
from typing import Any

from .drawdown import drawdown_analysis, static_share_path
from .models import (
    AssetSeries,
    FxSeries,
    PortfolioHolding,
    PortfolioInput,
    ProxyConsent,
    QualityFlag,
    ReasonCode,
    ReturnBasis,
    Status,
    ordered_quality_flags,
)
from .statistics import (
    _CanonicalFxSeries,
    _CanonicalProxyConsent,
    _CanonicalSeries,
    _SeriesBinding,
    _align_series_bindings,
    _canonicalize_asset_series,
    _canonicalize_fx_series,
    _canonicalize_proxy_consent,
    _validate_series_binding,
)
from .validation import enforce_finite_result, normalize_weights, unavailable

SCENARIO_REGISTRY_VERSION = "pfl-scenario-registry/0.1.0"

HISTORICAL_EPISODES: dict[str, dict[str, Any]] = {
    "DOTCOM_TECH_UNWIND": {
        "start": "2000-03-10",
        "end": "2002-10-09",
        "window_type": "BENCHMARK_PEAK_TO_TROUGH",
    },
    "GFC_HOUSING_CREDIT": {
        "start": "2007-10-09",
        "end": "2009-03-09",
        "window_type": "BENCHMARK_PEAK_TO_TROUGH",
    },
    "COVID_CRASH": {
        "start": "2020-02-19",
        "end": "2020-03-23",
        "window_type": "BENCHMARK_PEAK_TO_TROUGH",
    },
    "INFLATION_RATES_2022": {
        "start": "2022-01-03",
        "end": "2022-12-30",
        "window_type": "FIXED_CALENDAR_REGIME",
        "diagnostic_subwindow": {
            "start": "2022-01-03",
            "end": "2022-10-12",
            "basis": "S&P 500 price peak to trough",
        },
    },
}


def _canonicalize_portfolio(
    portfolio: object,
) -> tuple[PortfolioInput | None, dict[str, Any] | None]:
    if type(portfolio) is not PortfolioInput:
        return None, unavailable(
            ReasonCode.INVALID_INPUT,
            "Portfolio input must be an exact immutable PortfolioInput value.",
            required={"portfolio_type": "exact PortfolioInput", "holdings_type": "tuple"},
            observed={"behavior_bearing_portfolio": True},
        )
    holdings = portfolio.holdings
    reporting_currency = portfolio.reporting_currency
    if type(holdings) is not tuple or type(reporting_currency) is not str:
        return None, unavailable(
            ReasonCode.INVALID_INPUT,
            "Portfolio holdings and reporting currency must be immutable plain values.",
            required={"holdings_type": "tuple", "reporting_currency": "plain string"},
            observed={"malformed_portfolio_fields": True},
        )
    canonical_holdings: list[PortfolioHolding] = []
    for holding in holdings:
        if type(holding) is not PortfolioHolding:
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                "Holdings must be exact PortfolioHolding values.",
                required={"holding_type": "exact PortfolioHolding"},
                observed={"behavior_bearing_holding": True},
            )
        asset_id = holding.asset_id
        raw_weight = holding.raw_weight
        native_currency = holding.native_currency
        return_basis = holding.return_basis
        primary_scenario_bucket = holding.primary_scenario_bucket
        if (
            type(asset_id) is not str
            or not asset_id
            or type(raw_weight) not in (int, float)
            or isinstance(raw_weight, bool)
            or type(native_currency) is not str
            or type(return_basis) is not ReturnBasis
            or type(primary_scenario_bucket) is not str
        ):
            return None, unavailable(
                ReasonCode.INVALID_INPUT,
                "Holding identity, weight, currency, basis, and bucket must be plain values.",
                required={"holding_fields": "plain canonical values"},
                observed={"malformed_holding": True},
            )
        canonical_holdings.append(
            PortfolioHolding(
                asset_id,
                float(raw_weight),
                native_currency,
                return_basis,
                primary_scenario_bucket,
            )
        )
    return PortfolioInput(tuple(canonical_holdings), reporting_currency), None


def historical_episode_registry() -> dict[str, Any]:
    return {
        "registry_version": SCENARIO_REGISTRY_VERSION,
        "episodes": deepcopy(HISTORICAL_EPISODES),
    }


def historical_asset_availability(
    positive_weight_asset_ids: list[str],
    asset_inception_dates: dict[str, str],
    episode_id: str,
    *,
    proxy_opt_in: bool,
) -> dict[str, Any]:
    if type(episode_id) is not str:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Historical episode identity must be a plain string.",
            required={"episode_id": "plain string"},
            observed={"behavior_bearing_episode_id": True},
        )
    window = HISTORICAL_EPISODES.get(episode_id)
    if window is None:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            f"Unknown historical episode {episode_id}.",
            required={"episode_id": sorted(HISTORICAL_EPISODES)},
            observed={"episode_id": episode_id},
        )
    try:
        requested_start = date.fromisoformat(window["start"])
        inception_dates = {
            asset_id: date.fromisoformat(asset_inception_dates[asset_id])
            for asset_id in positive_weight_asset_ids
        }
    except (KeyError, TypeError, ValueError):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Every positive-weight asset requires a valid inception date.",
            affected_asset_ids=positive_weight_asset_ids,
            required={"inception_date": "YYYY-MM-DD"},
            observed={"inception_dates": asset_inception_dates},
        )
    unavailable_assets = sorted(
        asset_id
        for asset_id, inception_date in inception_dates.items()
        if inception_date > requested_start
    )
    if unavailable_assets and proxy_opt_in:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Proxy opt-in alone is insufficient without an explicit identity mapping and metadata.",
            affected_asset_ids=unavailable_assets,
            required={
                "proxy_asset_id": "present and distinct",
                "requested_asset_id": "present",
                "episode_context": episode_id,
                "proxy_metadata": "complete",
            },
            observed={"proxy_opt_in": True, "proxy_metadata": False},
        )
    if unavailable_assets:
        asset_id = unavailable_assets[0]
        return unavailable(
            ReasonCode.ASSET_NOT_EXIST,
            f"{asset_id} did not exist during {episode_id}; no proxy was authorized.",
            affected_asset_ids=unavailable_assets,
            required={
                "coverage_start": window["start"],
                "coverage_end": window["end"],
                "proxy_rule": "EXPLICIT_USER_OPT_IN",
            },
            observed={
                "inception_date": asset_inception_dates[asset_id],
                "proxy_opt_in": False,
            },
        )
    return {
        "status": Status.OK.value,
        "asset_ids": sorted(positive_weight_asset_ids),
        "quality_flags": [],
    }


def historical_replay(
    portfolio: PortfolioInput,
    series_by_asset: dict[str, AssetSeries],
    episode_id: str,
    *,
    fx_series: tuple[FxSeries, ...] = (),
    proxy_consents: tuple[ProxyConsent, ...] = (),
    price_only_opt_in_asset_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    if type(episode_id) is not str:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Historical episode identity must be a plain string.",
            required={"episode_id": "plain string"},
            observed={"behavior_bearing_episode_id": True},
        )
    window = HISTORICAL_EPISODES.get(episode_id)
    if window is None:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            f"Unknown historical episode {episode_id}.",
            required={"episode_id": sorted(HISTORICAL_EPISODES)},
            observed={"episode_id": episode_id},
        )
    canonical_portfolio, error = _canonicalize_portfolio(portfolio)
    if error is not None:
        return error
    assert canonical_portfolio is not None
    if type(series_by_asset) is not dict:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Historical series must be supplied in a plain dictionary snapshot.",
            required={"series_by_asset_type": "dict"},
            observed={"behavior_bearing_series_container": True},
        )
    canonical_series_by_asset: dict[str, _CanonicalSeries] = {}
    for mapping_asset_id, supplied_series in tuple(series_by_asset.items()):
        if type(mapping_asset_id) is not str or not mapping_asset_id:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Historical series mapping identifiers must be plain non-empty strings.",
                required={"mapping_asset_id": "plain non-empty string"},
                observed={"behavior_bearing_identifier": True},
            )
        canonical_series, error = _canonicalize_asset_series(supplied_series)
        if error is not None:
            return error
        assert canonical_series is not None
        if canonical_series.asset_id != mapping_asset_id:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Historical series mapping key must equal the canonical series identity.",
                affected_asset_ids=[mapping_asset_id],
                required={"series_asset_id": mapping_asset_id},
                observed={
                    "series_asset_id": canonical_series.asset_id,
                    "proxy_series_asset_id": canonical_series.asset_id,
                },
            )
        canonical_series_by_asset[mapping_asset_id] = canonical_series
    if type(proxy_consents) not in (tuple, list):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Proxy consents must be supplied in a finite concrete collection.",
            required={"proxy_consents_type": "tuple or list"},
            observed={"malformed_proxy_consent_container": True},
        )
    canonical_proxy_consents: list[_CanonicalProxyConsent] = []
    for supplied_consent in tuple(proxy_consents):
        canonical_consent, error = _canonicalize_proxy_consent(supplied_consent)
        if error is not None:
            return error
        assert canonical_consent is not None
        canonical_proxy_consents.append(canonical_consent)
    if type(fx_series) not in (tuple, list):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "FX series must be supplied in a finite concrete collection.",
            required={"fx_series_type": "tuple or list"},
            observed={"malformed_fx_series_container": True},
        )
    canonical_fx_series: list[_CanonicalFxSeries] = []
    for supplied_fx_series in tuple(fx_series):
        canonical_fx, error = _canonicalize_fx_series(supplied_fx_series)
        if error is not None:
            return error
        assert canonical_fx is not None
        canonical_fx_series.append(canonical_fx)
    if type(price_only_opt_in_asset_ids) not in (tuple, list):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Price-only consent identifiers must be a concrete collection of plain strings.",
            required={"price_only_opt_in_asset_ids": "tuple or list of strings"},
            observed={"malformed_price_only_consent": True},
        )
    canonical_price_only_opt_ins = tuple(price_only_opt_in_asset_ids)
    if any(type(asset_id) is not str for asset_id in canonical_price_only_opt_ins):
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Price-only consent identifiers must be plain strings.",
            required={"price_only_opt_in_asset_ids": "plain strings"},
            observed={"malformed_price_only_consent": True},
        )
    requested_start = date.fromisoformat(window["start"])
    requested_end = date.fromisoformat(window["end"])
    normalized = normalize_weights(
        (holding.asset_id, holding.raw_weight) for holding in canonical_portfolio.holdings
    )
    if normalized["status"] != Status.OK.value:
        return normalized
    holding_by_id = {
        holding.asset_id: holding for holding in canonical_portfolio.holdings
    }
    resolved_bindings: list[_SeriesBinding] = []
    flags: set[QualityFlag] = set()

    active_consents = [
        consent
        for consent in canonical_proxy_consents
        if consent.episode_id == episode_id
        and consent.affected_dates == (requested_start, requested_end)
    ]
    unknown_consent_assets = sorted(
        {consent.asset_id for consent in active_consents} - set(normalized["asset_ids"])
    )
    if unknown_consent_assets:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            "Proxy consent refers to an asset outside the requested portfolio.",
            affected_asset_ids=unknown_consent_assets,
            required={"requested_asset_ids": normalized["asset_ids"]},
            observed={"consent_asset_ids": unknown_consent_assets},
        )

    for asset_id in normalized["asset_ids"]:
        holding = holding_by_id[asset_id]
        source_series = canonical_series_by_asset.get(asset_id)
        if source_series is not None:
            identity_error, _ = _validate_series_binding(
                _SeriesBinding(asset_id, source_series)
            )
            if identity_error is not None:
                return identity_error
        did_not_exist = (
            source_series is not None
            and source_series.coverage.inception_date is not None
            and source_series.coverage.inception_date > requested_start
        )
        requires_proxy = source_series is None or did_not_exist
        if requires_proxy:
            matches = [
                consent
                for consent in active_consents
                if consent.asset_id == asset_id and consent.session_only
            ]
            if len(matches) > 1:
                return unavailable(
                    ReasonCode.INVALID_INPUT,
                    "Multiple active proxy consents exist for one requested asset and episode.",
                    affected_asset_ids=[asset_id],
                    required={"active_proxy_consents_maximum": 1},
                    observed={"active_proxy_consents": len(matches)},
                )
            consent = matches[0] if matches else None
            if consent is None:
                observed_inception = (
                    source_series.coverage.inception_date.isoformat()
                    if source_series is not None and source_series.coverage.inception_date
                    else None
                )
                if source_series is None:
                    return unavailable(
                        ReasonCode.MISSING_EPISODE_COVERAGE,
                        f"No identity-bound series or authorized proxy covers {asset_id} for {episode_id}.",
                        affected_asset_ids=[asset_id],
                        required={
                            "coverage_start": window["start"],
                            "coverage_end": window["end"],
                            "proxy_rule": "EXPLICIT_USER_OPT_IN",
                        },
                        observed={"series_supplied": False, "proxy_opt_in": False},
                    )
                return unavailable(
                    ReasonCode.ASSET_NOT_EXIST,
                    f"{asset_id} did not exist during {episode_id}; no proxy was authorized.",
                    affected_asset_ids=[asset_id],
                    required={
                        "coverage_start": window["start"],
                        "coverage_end": window["end"],
                        "proxy_rule": "EXPLICIT_USER_OPT_IN",
                    },
                    observed={
                        "inception_date": observed_inception,
                        "proxy_opt_in": consent is not None,
                    },
                )
            proxy = canonical_series_by_asset.get(consent.proxy_asset_id)
            if proxy is None:
                return unavailable(
                    ReasonCode.MISSING_EPISODE_COVERAGE,
                    "The explicitly authorized proxy series was not supplied.",
                    affected_asset_ids=[asset_id],
                    required={"proxy_asset_id": consent.proxy_asset_id},
                    observed={"proxy_series_supplied": False},
                )
            source_series = proxy
            proxy_binding = _SeriesBinding(
                asset_id, source_series, proxy_consent=consent
            )
            binding_error, _ = _validate_series_binding(
                proxy_binding,
                episode_id=episode_id,
                affected_dates=(requested_start, requested_end),
            )
            if binding_error is not None:
                return binding_error
            resolved_bindings.append(proxy_binding)
        else:
            assert source_series is not None
            resolved_bindings.append(_SeriesBinding(asset_id, source_series))
        assert source_series is not None
        if not requires_proxy and source_series.currency != holding.native_currency:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                f"Declared and supplied native currency differ for {asset_id}.",
                affected_asset_ids=[asset_id],
                required={"native_currency": holding.native_currency},
                observed={"native_currency": source_series.currency},
            )
        if not requires_proxy and source_series.return_basis != holding.return_basis:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                f"Declared and supplied return basis differ for {asset_id}.",
                affected_asset_ids=[asset_id],
                required={"return_basis": holding.return_basis.value},
                observed={"return_basis": source_series.return_basis.value},
            )

    aligned = _align_series_bindings(
        resolved_bindings,
        canonical_portfolio.reporting_currency,
        episode_id=episode_id,
        affected_dates=(requested_start, requested_end),
        fx_series=tuple(canonical_fx_series),
        price_only_opt_in_asset_ids=canonical_price_only_opt_ins,
    )
    if aligned["status"] != Status.OK.value:
        return aligned
    flags.update(QualityFlag(flag) for flag in aligned["quality_flags"])
    aligned_dates = [date.fromisoformat(day) for day in aligned["dates"]]
    eligible_starts = [
        day
        for day in aligned_dates
        if requested_start <= day <= requested_start + timedelta(days=5)
    ]
    eligible_ends = [
        day
        for day in aligned_dates
        if requested_end - timedelta(days=5) <= day <= requested_end
    ]
    if not eligible_starts or not eligible_ends:
        return unavailable(
            ReasonCode.MISSING_EPISODE_COVERAGE,
            f"Complete-case data does not cover both boundaries of {episode_id}.",
            affected_asset_ids=normalized["asset_ids"],
            required={
                "start": window["start"],
                "end": window["end"],
                "boundary_alignment_calendar_days": 5,
            },
            observed={
                "first_complete_case_date": aligned["dates"][0],
                "last_complete_case_date": aligned["dates"][-1],
            },
        )
    aligned_start = min(eligible_starts)
    aligned_end = max(eligible_ends)
    if aligned_start >= aligned_end:
        return unavailable(
            ReasonCode.MISSING_EPISODE_COVERAGE,
            f"Aligned boundaries are invalid for {episode_id}.",
            affected_asset_ids=normalized["asset_ids"],
            required={"start_before_end": True},
            observed={
                "aligned_start": aligned_start.isoformat(),
                "aligned_end": aligned_end.isoformat(),
            },
        )
    if aligned_start != requested_start or aligned_end != requested_end:
        flags.add(QualityFlag.BOUNDARY_ALIGNED)
    selected_indices = [
        index for index, day in enumerate(aligned_dates) if aligned_start <= day <= aligned_end
    ]
    selected_dates = [aligned["dates"][index] for index in selected_indices]
    selected_values = [aligned["values"][index] for index in selected_indices]
    if len(selected_dates) < 3:
        return unavailable(
            ReasonCode.INSUFFICIENT_OBSERVATIONS,
            f"Historical replay {episode_id} has fewer than three complete-case values.",
            affected_asset_ids=normalized["asset_ids"],
            required={"aligned_values_minimum": 3},
            observed={"aligned_values": len(selected_dates)},
        )
    gap_end_dates = [
        selected_dates[index]
        for index in range(1, len(selected_dates))
        if (
            (
                date.fromisoformat(selected_dates[index])
                - date.fromisoformat(selected_dates[index - 1])
            ).days
            > 7
        )
    ]
    if gap_end_dates:
        return unavailable(
            ReasonCode.GAPPED_SERIES,
            f"Historical replay {episode_id} contains a valuation gap over seven calendar days.",
            affected_asset_ids=normalized["asset_ids"],
            required={"maximum_gap_calendar_days": 7},
            observed={"gap_end_dates": gap_end_dates},
        )
    path = static_share_path(
        normalized["asset_ids"],
        normalized["normalized_weights"],
        selected_dates,
        selected_values,
        include_drawdown_summary=False,
    )
    if path["status"] != Status.OK.value:
        return path
    drawdown = drawdown_analysis(selected_dates, path["wealth"])
    if drawdown["status"] != Status.OK.value:
        return drawdown
    return enforce_finite_result({
        "status": Status.OK.value,
        "semantics": "HISTORICAL_REPLAY",
        "scenario_registry_version": SCENARIO_REGISTRY_VERSION,
        "episode_id": episode_id,
        "requested_window": {"start": window["start"], "end": window["end"]},
        "aligned_window": {"start": aligned_start.isoformat(), "end": aligned_end.isoformat()},
        "asset_ids": normalized["asset_ids"],
        "normalized_weights": normalized["normalized_weights"],
        "dates": selected_dates,
        "wealth": path["wealth"],
        "period_returns": path["period_returns"],
        "total_return": path["total_return"],
        "drawdown": drawdown,
        "observation_count": len(selected_dates),
        "date_range": [selected_dates[0], selected_dates[-1]],
        "units": {
            "wealth": "per_initial_portfolio_unit",
            "period_returns": "simple_arithmetic_return",
            "total_return": "simple_arithmetic_return",
            "drawdown": "simple_arithmetic_return",
        },
        "return_basis": aligned["return_basis"],
        "reporting_currency": canonical_portfolio.reporting_currency,
        "limitations": aligned["limitations"],
        "provenance": aligned["provenance"],
        "proxy_metadata": aligned["proxy_metadata"],
        "quality_flags": ordered_quality_flags(flags),
    }, affected_asset_ids=normalized["asset_ids"])
