"""Strict local portfolio, history, FX, and shock input snapshots."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .models import AssetSeries, CoverageMetadata, FxSeries, Observation, ReturnBasis
from .stress import SCENARIO_BUCKETS
from .validation import is_iso_4217


PORTFOLIO_REQUIRED_COLUMNS = frozenset({"asset", "weight"})
PORTFOLIO_OPTIONAL_COLUMNS = frozenset({"currency", "return_basis", "bucket"})
HISTORY_REQUIRED_COLUMNS = frozenset(
    {"asset", "date", "value", "currency", "return_basis", "source", "provenance"}
)
HISTORY_OPTIONAL_COLUMNS = frozenset({"inception_date", "as_of"})
FX_REQUIRED_COLUMNS = frozenset(
    {"reporting_currency", "local_currency", "date", "value", "provenance"}
)


class PortfolioInputError(ValueError):
    """A stable, machine-readable local-input failure."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "INVALID_INPUT",
        required: Mapping[str, Any] | None = None,
        observed: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.required = dict(required or {})
        self.observed = dict(observed or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "UNAVAILABLE",
            "reason_code": self.reason_code,
            "message": str(self),
            "affected_asset_ids": [],
            "required": dict(self.required),
            "observed": dict(self.observed),
        }


@dataclass(frozen=True, slots=True)
class _PortfolioSnapshot:
    rows: tuple[dict[str, Any], ...]
    reporting_currency: str | None


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PortfolioInputError(
                f"Duplicate JSON object member {key!r} is ambiguous.",
                reason_code="DUPLICATE_KEY",
                required={"json_object_member_names": "unique"},
                observed={"duplicate_key": key},
            )
        result[key] = value
    return result


def _read_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except UnicodeError as error:
        raise PortfolioInputError(
            f"Invalid UTF-8 text encoding in {path}: {error}."
        ) from error
    except OSError as error:
        raise PortfolioInputError(f"Cannot read {path}: {error.strerror or error}") from error
    except json.JSONDecodeError as error:
        raise PortfolioInputError(f"Invalid JSON in {path}: {error.msg} at line {error.lineno}") from error


def _reject_constant(value: str) -> None:
    raise PortfolioInputError(f"Non-finite JSON number {value!r} is forbidden.")


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames is None:
                raise PortfolioInputError(f"CSV {path} has no header row.")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise PortfolioInputError(f"CSV {path} contains duplicate column names.")
            return [dict(row) for row in reader]
    except UnicodeError as error:
        raise PortfolioInputError(
            f"Invalid UTF-8 text encoding in {path}: {error}."
        ) from error
    except csv.Error as error:
        raise PortfolioInputError(f"Malformed CSV in {path}: {error}.") from error
    except OSError as error:
        raise PortfolioInputError(f"Cannot read {path}: {error.strerror or error}") from error


def _records_from_source(source: Any, *, kind: str) -> tuple[list[Any], str | None]:
    reporting_currency: str | None = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        payload: Any = _read_csv(path) if suffix == ".csv" else _read_json(path) if suffix == ".json" else None
        if payload is None:
            raise PortfolioInputError(f"{kind} input must use a .csv or .json extension: {path}")
    else:
        payload = source

    if isinstance(payload, Mapping):
        payload = dict(payload)

    if kind == "portfolio" and isinstance(payload, dict):
        if "holdings" in payload:
            unexpected = set(payload) - {"holdings", "reporting_currency"}
            if unexpected:
                raise PortfolioInputError(
                    "Portfolio JSON object has unsupported fields: " + ", ".join(sorted(unexpected))
                )
            reporting_currency = payload.get("reporting_currency")
            payload = payload["holdings"]
        elif payload and all(_is_number(value) for value in payload.values()):
            payload = [{"asset": key, "weight": value} for key, value in payload.items()]
        else:
            raise PortfolioInputError(
                "Portfolio JSON must be a holdings list, an asset-to-weight mapping, or an object with holdings."
            )
    elif kind == "history" and isinstance(payload, dict):
        if set(payload) != {"history"}:
            raise PortfolioInputError("History JSON object must contain exactly the 'history' field.")
        payload = payload["history"]
    elif kind == "fx" and isinstance(payload, dict):
        if set(payload) != {"fx"}:
            raise PortfolioInputError("FX JSON object must contain exactly the 'fx' field.")
        payload = payload["fx"]

    if not isinstance(payload, (list, tuple)):
        raise PortfolioInputError(f"{kind.capitalize()} input must contain a finite list of records.")
    return list(payload), reporting_currency


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(float(value))


def _plain_record(value: Any, *, row_number: int, kind: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PortfolioInputError(f"{kind.capitalize()} row {row_number} must be an object/mapping.")
    if any(not isinstance(key, str) for key in value):
        raise PortfolioInputError(f"{kind.capitalize()} row {row_number} has a non-string field name.")
    return dict(value)


def _check_columns(
    row: dict[str, Any],
    *,
    required: frozenset[str],
    optional: frozenset[str],
    row_number: int,
    kind: str,
) -> None:
    missing = sorted(required - set(row))
    unknown = sorted(set(row) - required - optional)
    if missing:
        raise PortfolioInputError(
            f"{kind.capitalize()} row {row_number} is missing required fields: {', '.join(missing)}."
        )
    if unknown:
        raise PortfolioInputError(
            f"{kind.capitalize()} row {row_number} has unsupported or ambiguous fields: {', '.join(unknown)}."
        )


def _text(value: Any, *, field: str, row_number: int, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise PortfolioInputError(f"Row {row_number} field {field!r} must be text.")
    result = value.strip()
    if not result and not allow_empty:
        raise PortfolioInputError(f"Row {row_number} field {field!r} must not be empty.")
    return result


def _number(value: Any, *, field: str, row_number: int, positive: bool = False) -> float:
    if type(value) not in (str, int, float):
        raise PortfolioInputError(f"Row {row_number} field {field!r} must be numeric.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise PortfolioInputError(f"Row {row_number} field {field!r} must be numeric.") from error
    if isinstance(value, bool) or not math.isfinite(result) or (positive and result <= 0):
        requirement = "finite and positive" if positive else "finite"
        raise PortfolioInputError(f"Row {row_number} field {field!r} must be {requirement}.")
    return result


def _date(value: Any, *, field: str, row_number: int, optional: bool = False) -> date | None:
    if optional and (value is None or value == ""):
        return None
    raw = _text(value, field=field, row_number=row_number)
    try:
        return date.fromisoformat(raw)
    except ValueError as error:
        raise PortfolioInputError(f"Row {row_number} field {field!r} must use YYYY-MM-DD.") from error


def _basis(value: Any, *, row_number: int) -> ReturnBasis:
    raw = _text(value, field="return_basis", row_number=row_number)
    try:
        return ReturnBasis(raw)
    except ValueError as error:
        allowed = ", ".join(item.value for item in ReturnBasis)
        raise PortfolioInputError(f"Row {row_number} return_basis must be one of: {allowed}.") from error


def load_portfolio(source: Any) -> _PortfolioSnapshot:
    records, reporting_currency = _records_from_source(source, kind="portfolio")
    if not records:
        raise PortfolioInputError("Portfolio input contains no holdings.")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row_number, raw in enumerate(records, start=2):
        row = _plain_record(raw, row_number=row_number, kind="portfolio")
        _check_columns(
            row,
            required=PORTFOLIO_REQUIRED_COLUMNS,
            optional=PORTFOLIO_OPTIONAL_COLUMNS,
            row_number=row_number,
            kind="portfolio",
        )
        asset = _text(row["asset"], field="asset", row_number=row_number)
        if asset in seen:
            raise PortfolioInputError(f"Duplicate portfolio asset {asset!r}.")
        seen.add(asset)
        parsed: dict[str, Any] = {
            "asset": asset,
            "weight": _number(row["weight"], field="weight", row_number=row_number),
        }
        for field in ("currency", "return_basis", "bucket"):
            if field in row and row[field] not in (None, ""):
                parsed[field] = _text(row[field], field=field, row_number=row_number)
        if "currency" in parsed and not is_iso_4217(parsed["currency"]):
            raise PortfolioInputError(f"Row {row_number} currency must be an ISO-4217 code.")
        if "return_basis" in parsed:
            parsed["return_basis"] = _basis(parsed["return_basis"], row_number=row_number).value
        if "bucket" in parsed and parsed["bucket"] not in SCENARIO_BUCKETS:
            raise PortfolioInputError(
                f"Row {row_number} bucket must use the frozen scenario taxonomy."
            )
        rows.append(parsed)
    if reporting_currency is not None and type(reporting_currency) is not str:
        raise PortfolioInputError("Portfolio reporting_currency must be text.")
    return _PortfolioSnapshot(tuple(rows), reporting_currency)


def load_history(source: Any) -> dict[str, AssetSeries]:
    records, _ = _records_from_source(source, kind="history")
    if not records:
        raise PortfolioInputError("History input contains no observations.")
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for row_number, raw in enumerate(records, start=2):
        row = _plain_record(raw, row_number=row_number, kind="history")
        _check_columns(
            row,
            required=HISTORY_REQUIRED_COLUMNS,
            optional=HISTORY_OPTIONAL_COLUMNS,
            row_number=row_number,
            kind="history",
        )
        asset = _text(row["asset"], field="asset", row_number=row_number)
        grouped.setdefault(asset, []).append((row_number, row))

    output: dict[str, AssetSeries] = {}
    for asset in sorted(grouped):
        entries = grouped[asset]
        first_number, first = entries[0]
        currency = _text(first["currency"], field="currency", row_number=first_number)
        basis = _basis(first["return_basis"], row_number=first_number)
        source_name = _text(first["source"], field="source", row_number=first_number)
        provenance = _text(first["provenance"], field="provenance", row_number=first_number)
        inception = _date(first.get("inception_date"), field="inception_date", row_number=first_number, optional=True)
        as_of = _date(first.get("as_of"), field="as_of", row_number=first_number, optional=True)
        observations: list[Observation] = []
        for row_number, row in entries:
            comparable = (
                _text(row["currency"], field="currency", row_number=row_number),
                _basis(row["return_basis"], row_number=row_number),
                _text(row["source"], field="source", row_number=row_number),
                _text(row["provenance"], field="provenance", row_number=row_number),
                _date(row.get("inception_date"), field="inception_date", row_number=row_number, optional=True),
                _date(row.get("as_of"), field="as_of", row_number=row_number, optional=True),
            )
            if comparable != (currency, basis, source_name, provenance, inception, as_of):
                raise PortfolioInputError(
                    f"History metadata changes within asset {asset!r}; split it into one unambiguous series."
                )
            observations.append(
                Observation(
                    _date(row["date"], field="date", row_number=row_number) or date.min,
                    _number(row["value"], field="value", row_number=row_number, positive=True),
                )
            )
        output[asset] = AssetSeries(
            asset,
            currency,
            basis,
            tuple(observations),
            CoverageMetadata(source_name, provenance, inception, as_of),
        )
    return output


def load_fx(source: Any | None) -> tuple[FxSeries, ...]:
    if source is None:
        return ()
    records, _ = _records_from_source(source, kind="fx")
    grouped: dict[tuple[str, str, str], list[tuple[int, dict[str, Any]]]] = {}
    for row_number, raw in enumerate(records, start=2):
        row = _plain_record(raw, row_number=row_number, kind="fx")
        _check_columns(
            row,
            required=FX_REQUIRED_COLUMNS,
            optional=frozenset(),
            row_number=row_number,
            kind="fx",
        )
        key = (
            _text(row["reporting_currency"], field="reporting_currency", row_number=row_number),
            _text(row["local_currency"], field="local_currency", row_number=row_number),
            _text(row["provenance"], field="provenance", row_number=row_number),
        )
        grouped.setdefault(key, []).append((row_number, row))
    pairs = [(reporting, local) for reporting, local, _ in grouped]
    if len(pairs) != len(set(pairs)):
        raise PortfolioInputError("FX provenance changes within a currency pair.")
    return tuple(
        FxSeries(
            reporting,
            local,
            tuple(
                Observation(
                    _date(row["date"], field="date", row_number=row_number) or date.min,
                    _number(row["value"], field="value", row_number=row_number, positive=True),
                )
                for row_number, row in grouped[(reporting, local, provenance)]
            ),
            provenance,
        )
        for reporting, local, provenance in sorted(grouped)
    )


def load_shocks(source: Any) -> dict[str, float]:
    payload = _read_json(Path(source)) if isinstance(source, (str, Path)) else source
    if not isinstance(payload, Mapping) or not payload:
        raise PortfolioInputError("Shocks must be a non-empty JSON object mapping asset to arithmetic shock.")
    payload = dict(payload)
    shocks: dict[str, float] = {}
    raw_asset_by_canonical: dict[str, str] = {}
    for asset, value in payload.items():
        if type(asset) is not str or not asset.strip():
            raise PortfolioInputError("Shock asset identifiers must be non-empty strings.")
        canonical_asset = asset.strip()
        previous_raw_asset = raw_asset_by_canonical.get(canonical_asset)
        if previous_raw_asset is not None and previous_raw_asset != asset:
            raise PortfolioInputError(
                "Shock identifiers collide after surrounding-whitespace normalization: "
                f"{previous_raw_asset!r} and {asset!r} both become {canonical_asset!r}.",
                reason_code="IDENTIFIER_COLLISION",
                required={"normalized_shock_identifiers": "unique"},
                observed={
                    "canonical_identifier": canonical_asset,
                    "raw_identifiers": [previous_raw_asset, asset],
                    "normalization": "STRIP_SURROUNDING_WHITESPACE",
                },
            )
        raw_asset_by_canonical[canonical_asset] = asset
        shocks[canonical_asset] = _number(value, field="shock", row_number=1)
    return shocks
