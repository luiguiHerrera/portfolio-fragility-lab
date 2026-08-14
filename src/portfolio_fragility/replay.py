"""Versioned historical replay over supplied, provider-independent series."""

from __future__ import annotations

from dataclasses import replace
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
    Status,
    ordered_quality_flags,
)
from .statistics import align_asset_series
from .validation import normalize_weights, unavailable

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
    },
    "2022_EQUITY_DRAWDOWN_DIAGNOSTIC": {
        "start": "2022-01-03",
        "end": "2022-10-12",
        "window_type": "DIAGNOSTIC_SUBWINDOW",
        "parent_episode_id": "INFLATION_RATES_2022",
    },
}


def historical_episode_registry() -> dict[str, Any]:
    return {
        "registry_version": SCENARIO_REGISTRY_VERSION,
        "episodes": {episode_id: dict(window) for episode_id, window in HISTORICAL_EPISODES.items()},
    }


def _proxy_for(
    asset_id: str,
    episode_id: str,
    requested_start: date,
    requested_end: date,
    consents: tuple[ProxyConsent, ...],
) -> ProxyConsent | None:
    matches = [
        consent
        for consent in consents
        if consent.asset_id == asset_id
        and consent.episode_id == episode_id
        and consent.session_only
        and consent.affected_dates == (requested_start, requested_end)
    ]
    return matches[0] if len(matches) == 1 else None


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
    resolved_series: list[AssetSeries] = []
    proxy_metadata: list[dict[str, Any]] = []
    flags: set[QualityFlag] = set()

    for asset_id in normalized["asset_ids"]:
        holding = holding_by_id[asset_id]
        source_series = series_by_asset.get(asset_id)
        if source_series is None:
            return unavailable(
                ReasonCode.MISSING_EPISODE_COVERAGE,
                f"No supplied series covers {asset_id} for {episode_id}.",
                affected_asset_ids=[asset_id],
                required={"coverage_start": window["start"], "coverage_end": window["end"]},
                observed={"series_supplied": False},
            )
        did_not_exist = (
            source_series.coverage.inception_date is not None
            and source_series.coverage.inception_date > requested_start
        )
        if did_not_exist:
            consent = _proxy_for(
                asset_id, episode_id, requested_start, requested_end, proxy_consents
            )
            proxy = series_by_asset.get(consent.proxy_asset_id) if consent is not None else None
            if consent is None or proxy is None:
                observed_inception = (
                    source_series.coverage.inception_date.isoformat()
                    if source_series is not None and source_series.coverage.inception_date
                    else None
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
            source_series = replace(proxy, asset_id=asset_id)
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
        assert source_series is not None
        if source_series.currency != holding.native_currency:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                f"Declared and supplied native currency differ for {asset_id}.",
                affected_asset_ids=[asset_id],
                required={"native_currency": holding.native_currency},
                observed={"native_currency": source_series.currency},
            )
        if source_series.return_basis != holding.return_basis:
            return unavailable(
                ReasonCode.INVALID_INPUT,
                f"Declared and supplied return basis differ for {asset_id}.",
                affected_asset_ids=[asset_id],
                required={"return_basis": holding.return_basis.value},
                observed={"return_basis": source_series.return_basis.value},
            )
        resolved_series.append(source_series)

    aligned = align_asset_series(
        resolved_series,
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
    return {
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
    }
