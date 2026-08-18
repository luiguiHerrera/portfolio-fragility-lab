"""Provider-independent contracts for optional, local market-data acquisition."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from .inputs import PortfolioInputError
from .validation import is_iso_4217


DATA_SCHEMA_VERSION = "pfl-data/0.1.0"


class MarketDataError(PortfolioInputError):
    """Stable local/provider acquisition failure with a machine-readable reason."""


class DataBasis(StrEnum):
    """Acquisition semantics; deliberately separate from analytical ReturnBasis."""

    TOTAL_RETURN = "TOTAL_RETURN"
    ADJUSTED_PRICE = "ADJUSTED_PRICE"
    PRICE_ONLY = "PRICE_ONLY"
    UNVERIFIED = "UNVERIFIED"


def _freeze_json(value: Any, *, field: str) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is datetime:
        return value.isoformat()
    if type(value) is date:
        return value.isoformat()
    if type(value) is float:
        if not math.isfinite(value):
            raise MarketDataError(
                f"{field} must not contain non-finite numbers.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        return value
    if isinstance(value, Mapping):
        if type(value) is not dict:
            raise MarketDataError(
                f"{field} mappings must be exact plain dictionaries.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        if any(type(key) is not str for key in value):
            raise MarketDataError(
                f"{field} object keys must be strings.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        return MappingProxyType(
            {key: _freeze_json(item, field=field) for key, item in value.items()}
        )
    if type(value) in (list, tuple):
        return tuple(_freeze_json(item, field=field) for item in value)
    raise MarketDataError(
        f"{field} contains a non-JSON value of type {type(value).__name__}.",
        reason_code="INVALID_ACQUISITION_RESULT",
    )


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class MarketObservation:
    date: date
    value: float
    dividend: float
    split_ratio: float
    provider_values: Mapping[str, float]

    def __post_init__(self) -> None:
        if type(self.date) is not date:
            raise MarketDataError(
                "Observation date must be a plain datetime.date.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        for field_name in ("value", "dividend", "split_ratio"):
            value = getattr(self, field_name)
            if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
                raise MarketDataError(
                    f"Observation {self.date.isoformat()} has non-finite {field_name}.",
                    reason_code="MALFORMED_PROVIDER_DATA",
                    required={field_name: "finite number"},
                    observed={field_name: repr(value)},
                )
        if self.value <= 0 or self.dividend < 0 or self.split_ratio < 0:
            raise MarketDataError(
                f"Observation {self.date.isoformat()} has an invalid market value or action.",
                reason_code="MALFORMED_PROVIDER_DATA",
                required={"value": "> 0", "dividend": ">= 0", "split_ratio": ">= 0"},
            )
        if type(self.provider_values) is not dict:
            raise MarketDataError(
                "provider_values must be an exact plain dictionary.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        frozen_values = _freeze_json(self.provider_values, field="provider_values")
        if not isinstance(frozen_values, Mapping) or not frozen_values:
            raise MarketDataError(
                "provider_values must be a non-empty JSON object.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        for name, value in frozen_values.items():
            if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
                raise MarketDataError(
                    f"provider_values field {name!r} must be finite numeric evidence.",
                    reason_code="INVALID_ACQUISITION_RESULT",
                )
        object.__setattr__(self, "provider_values", frozen_values)


@dataclass(frozen=True, slots=True)
class AcquiredHistory:
    user_symbol: str
    canonical_asset_id: str
    provider: str
    provider_symbol: str
    asset_class: str
    exchange_or_market: str
    currency: str
    data_basis: DataBasis
    requested_start: date | None
    requested_end: date | None
    observations: tuple[MarketObservation, ...]
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        for field_name in (
            "user_symbol",
            "canonical_asset_id",
            "provider",
            "provider_symbol",
            "asset_class",
            "exchange_or_market",
        ):
            value = getattr(self, field_name)
            if type(value) is not str or not value:
                raise MarketDataError(
                    f"{field_name} must be non-empty text.",
                    reason_code="INVALID_ACQUISITION_RESULT",
                )
        if not isinstance(self.data_basis, DataBasis):
            raise MarketDataError(
                "data_basis must be a closed DataBasis value.",
                reason_code="UNKNOWN_DATA_BASIS",
            )
        if type(self.observations) is not tuple or any(
            type(item) is not MarketObservation for item in self.observations
        ):
            raise MarketDataError(
                "observations must be a tuple of MarketObservation values.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        for field_name in ("requested_start", "requested_end"):
            value = getattr(self, field_name)
            if value is not None and type(value) is not date:
                raise MarketDataError(
                    f"{field_name} must be a plain datetime.date or None.",
                    reason_code="INVALID_ACQUISITION_RESULT",
                )
        if (self.requested_start is None) != (self.requested_end is None):
            raise MarketDataError(
                "requested_start and requested_end must be present together.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        if (
            self.requested_start is not None
            and self.requested_end is not None
            and self.requested_start > self.requested_end
        ):
            raise MarketDataError(
                "requested_start must be on or before requested_end.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        if not self.observations:
            raise MarketDataError(
                f"No observations were returned for {self.user_symbol!r}.",
                reason_code="NO_OBSERVATIONS",
            )
        if not is_iso_4217(self.currency):
            raise MarketDataError(
                f"Provider currency for {self.user_symbol!r} is missing or unqualified.",
                reason_code="CURRENCY_UNKNOWN",
                required={"currency": "uppercase ISO-4217 code"},
                observed={"currency": self.currency},
            )
        dates = [item.date for item in self.observations]
        if len(dates) != len(set(dates)):
            raise MarketDataError(
                f"Provider history for {self.user_symbol!r} contains duplicate dates.",
                reason_code="DUPLICATE_DATE",
            )
        if dates != sorted(dates):
            raise MarketDataError(
                f"Provider history for {self.user_symbol!r} is not strictly date-sorted.",
                reason_code="UNSORTED_DATE",
            )
        if self.requested_start is not None and dates[0] < self.requested_start:
            raise MarketDataError(
                "Provider returned observations before the requested start date.",
                reason_code="MALFORMED_PROVIDER_DATA",
            )
        if self.requested_end is not None and dates[-1] > self.requested_end:
            raise MarketDataError(
                "Provider returned observations after the requested inclusive end date.",
                reason_code="MALFORMED_PROVIDER_DATA",
            )
        if type(self.provenance) is not dict:
            raise MarketDataError(
                "provenance must be an exact plain dictionary.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        object.__setattr__(self, "provenance", _freeze_json(self.provenance, field="provenance"))

    @property
    def coverage(self) -> dict[str, Any]:
        return {
            "requested_start": self.requested_start.isoformat() if self.requested_start else None,
            "requested_end": self.requested_end.isoformat() if self.requested_end else None,
            "actual_start": self.observations[0].date.isoformat(),
            "actual_end": self.observations[-1].date.isoformat(),
            "observation_count": len(self.observations),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_symbol": self.user_symbol,
            "canonical_asset_id": self.canonical_asset_id,
            "provider": self.provider,
            "provider_symbol": self.provider_symbol,
            "asset_class": self.asset_class,
            "exchange_or_market": self.exchange_or_market,
            "currency": self.currency,
            "data_basis": self.data_basis.value,
            "analytical_eligibility": {
                "status": "UNAVAILABLE",
                "reason_code": "RETURN_BASIS_NOT_AUTHORIZED",
                "message": (
                    "Acquired provider history is not automatically classified as a frozen PFL "
                    "analytical return basis. Do not pass this series to analyze/replay without "
                    "a separately authorized transformation."
                ),
            },
            "coverage": self.coverage,
            "observations": [
                {
                    "date": item.date.isoformat(),
                    "value": item.value,
                    "dividend": item.dividend,
                    "split_ratio": item.split_ratio,
                    "provider_values": _thaw_json(item.provider_values),
                }
                for item in self.observations
            ],
            "provenance": _thaw_json(self.provenance),
        }


@dataclass(frozen=True, slots=True)
class MarketDataBundle:
    assets: tuple[AcquiredHistory, ...]
    generated_at: datetime

    def __post_init__(self) -> None:
        if type(self.assets) is not tuple or any(
            type(item) is not AcquiredHistory for item in self.assets
        ):
            raise MarketDataError(
                "assets must be a tuple of AcquiredHistory values.",
                reason_code="INVALID_ACQUISITION_RESULT",
            )
        if not self.assets:
            raise MarketDataError("A market-data bundle requires at least one asset.")
        identities = [item.canonical_asset_id for item in self.assets]
        if len(identities) != len(set(identities)):
            raise MarketDataError(
                "Acquisition results contain duplicate canonical asset identities.",
                reason_code="IDENTIFIER_COLLISION",
                observed={"canonical_asset_ids": identities},
            )
        if (
            type(self.generated_at) is not datetime
            or self.generated_at.tzinfo is None
            or self.generated_at.utcoffset() is None
        ):
            raise MarketDataError("generated_at must be timezone-aware.")

    def to_dict(self) -> dict[str, Any]:
        ordered_assets = sorted(self.assets, key=lambda item: item.canonical_asset_id)
        data = {
            "assets": [item.to_dict() for item in ordered_assets],
            "locality": "LOCAL_USER_SIDE_ACQUISITION",
            "portfolio_weights_transmitted": False,
        }
        canonical_data = json.dumps(
            data, allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        return {
            "schema_version": DATA_SCHEMA_VERSION,
            "operation": "fetch",
            "status": "OK",
            "generated_at": self.generated_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "data_digest_sha256": hashlib.sha256(canonical_data).hexdigest(),
            "data": data,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, indent=indent, sort_keys=True)


def make_bundle(
    assets: Iterable[AcquiredHistory],
    *,
    clock: Callable[[], datetime] | None = None,
) -> MarketDataBundle:
    timestamp = (clock or (lambda: datetime.now(timezone.utc)))()
    return MarketDataBundle(tuple(assets), timestamp)


def export_bundle(bundle: MarketDataBundle, destination: str | Path) -> Path:
    """Write a complete local bundle, refusing to overwrite an existing file."""

    if type(bundle) is not MarketDataBundle:
        raise MarketDataError(
            "bundle must be a qualified MarketDataBundle.",
            reason_code="INVALID_ACQUISITION_RESULT",
        )
    if not isinstance(destination, (str, Path)) or isinstance(destination, bool):
        raise MarketDataError(
            "Market-data output path must be text or pathlib.Path.",
            reason_code="INVALID_OUTPUT",
        )
    path = Path(destination)
    if path.suffix.lower() not in {".json", ".pfl-data.json"} and not path.name.endswith(
        ".pfl-data.json"
    ):
        raise MarketDataError(
            "Market-data output must use .json or .pfl-data.json.",
            reason_code="INVALID_OUTPUT",
        )
    serialized = bundle.to_json() + "\n"
    created = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            created = True
            handle.write(serialized)
    except FileExistsError as error:
        raise MarketDataError(
            f"Refusing to overwrite existing output: {path}",
            reason_code="OUTPUT_EXISTS",
        ) from error
    except OSError as error:
        if created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise MarketDataError(
            f"Cannot write market-data output {path}: {error.strerror or error}.",
            reason_code="OUTPUT_ERROR",
        ) from error
    return path
