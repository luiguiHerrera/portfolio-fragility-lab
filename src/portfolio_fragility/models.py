"""Provider-independent input models and frozen status semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any


class Status(StrEnum):
    OK = "OK"
    UNAVAILABLE = "UNAVAILABLE"


class RecoveryStatus(StrEnum):
    RECOVERED = "RECOVERED"
    NOT_RECOVERED_BY_AS_OF = "NOT_RECOVERED_BY_AS_OF"


class ReasonCode(StrEnum):
    ASSET_NOT_EXIST = "ASSET_NOT_EXIST"
    INSUFFICIENT_OBSERVATIONS = "INSUFFICIENT_OBSERVATIONS"
    MISSING_EPISODE_COVERAGE = "MISSING_EPISODE_COVERAGE"
    FX_UNAVAILABLE = "FX_UNAVAILABLE"
    UNADJUSTED_PRICE = "UNADJUSTED_PRICE"
    UNAVAILABLE_PRICE_ONLY = "UNAVAILABLE_PRICE_ONLY"
    GAPPED_SERIES = "GAPPED_SERIES"
    ZERO_PORTFOLIO_VOLATILITY = "ZERO_PORTFOLIO_VOLATILITY"
    INSUFFICIENT_HOLDINGS = "INSUFFICIENT_HOLDINGS"
    DEGENERATE_CORRELATION = "DEGENERATE_CORRELATION"
    UNSUPPORTED_PORTFOLIO = "UNSUPPORTED_PORTFOLIO"
    INVALID_COUNTERFACTUAL = "INVALID_COUNTERFACTUAL"
    INVALID_INPUT = "INVALID_INPUT"


class QualityFlag(StrEnum):
    LOW_SAMPLE = "LOW_SAMPLE"
    PRICE_RETURN_ONLY = "PRICE_RETURN_ONLY"
    MIXED_RETURN_BASIS = "MIXED_RETURN_BASIS"
    USES_PROXY = "USES_PROXY"
    BOUNDARY_ALIGNED = "BOUNDARY_ALIGNED"
    GAPPED_SERIES = "GAPPED_SERIES"


QUALITY_FLAG_ORDER = tuple(QualityFlag)


class ReturnBasis(StrEnum):
    TOTAL_RETURN = "TOTAL_RETURN"
    PRICE_RETURN_SPLIT_ADJUSTED = "PRICE_RETURN_SPLIT_ADJUSTED"
    UNADJUSTED_PRICE = "UNADJUSTED_PRICE"


@dataclass(frozen=True, slots=True)
class Observation:
    date: date
    value: float


@dataclass(frozen=True, slots=True)
class CoverageMetadata:
    source: str
    provenance: str
    inception_date: date | None = None
    as_of: date | None = None


@dataclass(frozen=True, slots=True)
class AssetSeries:
    asset_id: str
    currency: str
    return_basis: ReturnBasis
    observations: tuple[Observation, ...]
    coverage: CoverageMetadata


@dataclass(frozen=True, slots=True)
class SeriesBinding:
    requested_asset_id: str
    series: AssetSeries
    proxy_asset_id: str | None = None


@dataclass(frozen=True, slots=True)
class FxSeries:
    reporting_currency: str
    local_currency: str
    observations: tuple[Observation, ...]
    provenance: str


@dataclass(frozen=True, slots=True)
class PortfolioHolding:
    asset_id: str
    raw_weight: float
    native_currency: str
    return_basis: ReturnBasis
    primary_scenario_bucket: str = "OTHER"


@dataclass(frozen=True, slots=True)
class PortfolioInput:
    holdings: tuple[PortfolioHolding, ...]
    reporting_currency: str


@dataclass(frozen=True, slots=True)
class ProxyConsent:
    asset_id: str
    episode_id: str
    proxy_asset_id: str
    proxy_name: str
    source: str
    mapping_rationale: str
    affected_dates: tuple[date, date]
    visible_limitation: str
    session_only: bool = True


@dataclass(frozen=True, slots=True)
class UnavailableResult:
    reason_code: ReasonCode
    message: str
    affected_asset_ids: tuple[str, ...] = ()
    required: dict[str, Any] = field(default_factory=dict)
    observed: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": Status.UNAVAILABLE.value,
            "reason_code": self.reason_code.value,
            "message": self.message,
            "affected_asset_ids": sorted(set(self.affected_asset_ids)),
            "required": self.required,
            "observed": self.observed,
        }


def ordered_quality_flags(flags: set[QualityFlag] | list[QualityFlag]) -> list[str]:
    selected = set(flags)
    return [flag.value for flag in QUALITY_FLAG_ORDER if flag in selected]
