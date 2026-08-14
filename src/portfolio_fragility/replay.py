"""Versioned historical replay over supplied, provider-independent series."""

from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
from typing import Any

from .drawdown import drawdown_analysis, static_share_path
from .models import (
    AssetSeries,
    FxSeries,
    PortfolioInput,
    ProxyConsent,
    QualityFlag,
    ReasonCode,
    SeriesBinding,
    Status,
    ordered_quality_flags,
)
from .statistics import align_series_bindings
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
    window = HISTORICAL_EPISODES.get(episode_id)
    if window is None:
        return unavailable(
            ReasonCode.INVALID_INPUT,
            f"Unknown historical episode {episode_id}.",
            required={"episode_id": sorted(HISTORICAL_EPISODES)},
            observed={"episode_id": episode_id},
        )
    requested_start = date.fromisoformat(window["start"])
    requested_end = date.fromisoformat(window["end"])
    normalized = normalize_weights(
        (holding.asset_id, holding.raw_weight) for holding in portfolio.holdings
    )
    if normalized["status"] != Status.OK.value:
        return normalized
    holding_by_id = {holding.asset_id: holding for holding in portfolio.holdings}
    resolved_bindings: list[SeriesBinding] = []
    proxy_metadata: list[dict[str, Any]] = []
    flags: set[QualityFlag] = set()

    active_consents = [
        consent
        for consent in proxy_consents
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
        source_series = series_by_asset.get(asset_id)
        if source_series is not None and source_series.asset_id != asset_id:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                "Supplied historical series identity does not match the requested asset.",
                affected_asset_ids=[asset_id],
                required={"requested_asset_id": asset_id, "series_asset_id": asset_id},
                observed={"series_asset_id": source_series.asset_id},
            )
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
            required_text = (
                consent.proxy_asset_id,
                consent.proxy_name,
                consent.source,
                consent.mapping_rationale,
                consent.visible_limitation,
            )
            if (
                consent.proxy_asset_id == asset_id
                or any(not isinstance(value, str) or not value.strip() for value in required_text)
            ):
                return unavailable(
                    ReasonCode.INVALID_INPUT,
                    "Proxy consent identity and visible metadata must be complete and explicit.",
                    affected_asset_ids=[asset_id],
                    required={
                        "requested_asset_id": "present",
                        "proxy_asset_id": "present and distinct",
                        "episode_context": episode_id,
                        "proxy_metadata": "non-empty",
                    },
                    observed={"proxy_asset_id": consent.proxy_asset_id},
                )
            proxy = series_by_asset.get(consent.proxy_asset_id)
            if proxy is None:
                return unavailable(
                    ReasonCode.MISSING_EPISODE_COVERAGE,
                    "The explicitly authorized proxy series was not supplied.",
                    affected_asset_ids=[asset_id],
                    required={"proxy_asset_id": consent.proxy_asset_id},
                    observed={"proxy_series_supplied": False},
                )
            if proxy.asset_id != consent.proxy_asset_id:
                return unavailable(
                    ReasonCode.INVALID_INPUT,
                    "Supplied proxy series identity does not match the authorized proxy.",
                    affected_asset_ids=[asset_id],
                    required={"proxy_asset_id": consent.proxy_asset_id},
                    observed={"proxy_series_asset_id": proxy.asset_id},
                )
            source_series = proxy
            resolved_bindings.append(
                SeriesBinding(asset_id, source_series, proxy_asset_id=consent.proxy_asset_id)
            )
            flags.add(QualityFlag.USES_PROXY)
            proxy_metadata.append(
                {
                    "asset_id": asset_id,
                    "proxy_asset_id": consent.proxy_asset_id,
                    "proxy_name": consent.proxy_name,
                    "source": consent.source,
                    "return_basis": proxy.return_basis.value,
                    "currency": proxy.currency,
                    "mapping_rationale": consent.mapping_rationale,
                    "affected_dates": [day.isoformat() for day in consent.affected_dates],
                    "visible_limitation": consent.visible_limitation,
                    "consent_scope": "SESSION_ONLY_PER_ASSET_EPISODE_MAPPING",
                }
            )
        else:
            assert source_series is not None
            resolved_bindings.append(SeriesBinding(asset_id, source_series))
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

    aligned = align_series_bindings(
        resolved_bindings,
        portfolio.reporting_currency,
        fx_series=fx_series,
        price_only_opt_in_asset_ids=price_only_opt_in_asset_ids,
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
        "reporting_currency": portfolio.reporting_currency,
        "limitations": aligned["limitations"],
        "provenance": aligned["provenance"],
        "proxy_metadata": proxy_metadata,
        "quality_flags": ordered_quality_flags(flags),
    }, affected_asset_ids=normalized["asset_ids"])
