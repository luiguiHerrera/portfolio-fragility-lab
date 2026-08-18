"""Optional local Yahoo connector. Importing core PFL never imports yfinance."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Mapping

from .market_data import AcquiredHistory, DataBasis, MarketDataError, MarketObservation
from .validation import is_iso_4217


_METADATA_FIELDS = (
    "symbol",
    "exchangeName",
    "fullExchangeName",
    "instrumentType",
    "currency",
    "timezone",
    "exchangeTimezoneName",
    "exchangeTimezoneShortName",
    "firstTradeDate",
)
_EXPLICIT_LISTING_REQUIRED = frozenset({"VUAA"})
_ASSET_CLASSES = frozenset({"EQUITY", "ETF"})


def _load_yfinance() -> Any:
    try:
        return importlib.import_module("yfinance")
    except ModuleNotFoundError as error:
        if error.name == "yfinance":
            raise MarketDataError(
                "Yahoo acquisition requires the optional dependency. Install with "
                "`pip install 'portfolio-fragility[yahoo]'`.",
                reason_code="OPTIONAL_DEPENDENCY_MISSING",
                required={"optional_extra": "yahoo"},
            ) from error
        raise MarketDataError(
            f"The installed yfinance dependency is incomplete: {error}.",
            reason_code="OPTIONAL_DEPENDENCY_BROKEN",
        ) from error
    except Exception as error:
        raise MarketDataError(
            f"The installed yfinance dependency could not be imported: {type(error).__name__}: {error}.",
            reason_code="OPTIONAL_DEPENDENCY_BROKEN",
        ) from error


def _plain_date(value: Any, *, field: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if type(value) is not str:
        raise MarketDataError(
            f"{field} must be a YYYY-MM-DD date.",
            reason_code="INVALID_DATE_RANGE",
        )
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise MarketDataError(
            f"{field} must be a YYYY-MM-DD date.",
            reason_code="INVALID_DATE_RANGE",
        ) from error


def _number(value: Any, *, field: str, day: date, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise MarketDataError(
            f"Yahoo returned boolean {field!r} for {day.isoformat()}.",
            reason_code="MALFORMED_PROVIDER_DATA",
        )
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise MarketDataError(
            f"Yahoo returned non-numeric {field!r} for {day.isoformat()}.",
            reason_code="MALFORMED_PROVIDER_DATA",
        ) from error
    if not math.isfinite(result) or (positive and result <= 0):
        raise MarketDataError(
            f"Yahoo returned invalid {field!r} for {day.isoformat()}.",
            reason_code="MALFORMED_PROVIDER_DATA",
            required={field: "finite and positive" if positive else "finite"},
            observed={field: repr(value)},
        )
    return result


def _calendar_date(index_value: Any) -> tuple[date, str | None]:
    try:
        timezone_name: str | None = None
        tz = getattr(index_value, "tzinfo", None)
        if tz is not None:
            timezone_name = str(tz)
        if isinstance(index_value, datetime) and (
            index_value.tzinfo is None or index_value.utcoffset() is None
        ):
            raise MarketDataError(
                "Yahoo returned a timezone-naive daily observation date.",
                reason_code="MALFORMED_PROVIDER_DATA",
            )
        if isinstance(index_value, datetime):
            day = index_value.date()
        else:
            raise MarketDataError(
                f"Yahoo returned an unsupported observation date {index_value!r}.",
                reason_code="MALFORMED_PROVIDER_DATA",
            )
    except MarketDataError:
        raise
    except Exception as error:
        raise MarketDataError(
            f"Yahoo returned an invalid observation date {index_value!r}.",
            reason_code="MALFORMED_PROVIDER_DATA",
        ) from error
    if type(day) is not date:
        raise MarketDataError(
            f"Yahoo returned an unsupported observation date {index_value!r}.",
            reason_code="MALFORMED_PROVIDER_DATA",
        )
    return day, timezone_name


@dataclass(frozen=True, slots=True)
class _RawYahooHistory:
    user_symbol: str
    metadata: Mapping[str, Any]
    rows: tuple[tuple[Any, Mapping[str, Any]], ...]
    request: Mapping[str, Any]


class YahooSource:
    """Acquire Yahoo history on the caller's computer through optional yfinance."""

    def __init__(self, yfinance_module: Any | None = None) -> None:
        self._yf = yfinance_module if yfinance_module is not None else _load_yfinance()

    def fetch(
        self,
        symbol: str,
        *,
        start: date | str | None = None,
        end: date | str | None = None,
        basis: DataBasis | str = DataBasis.ADJUSTED_PRICE,
    ) -> AcquiredHistory:
        if type(symbol) is not str or not symbol.strip() or symbol != symbol.strip():
            raise MarketDataError(
                "Yahoo symbol must be a non-empty string without surrounding whitespace.",
                reason_code="INVALID_SYMBOL",
            )
        if symbol.upper() in _EXPLICIT_LISTING_REQUIRED:
            raise MarketDataError(
                f"Yahoo symbol {symbol!r} has multiple listings; supply an explicit "
                "exchange-qualified provider symbol such as VUAA.L or VUAA.MI.",
                reason_code="IDENTITY_AMBIGUOUS",
                required={"provider_symbol": "explicit listing identity"},
            )
        requested_start = _plain_date(start, field="start")
        requested_end = _plain_date(end, field="end")
        if (requested_start is None) != (requested_end is None):
            raise MarketDataError(
                "start and end must be supplied together.",
                reason_code="INVALID_DATE_RANGE",
            )
        if requested_start is not None and requested_start > requested_end:
            raise MarketDataError(
                "start must be on or before end.",
                reason_code="INVALID_DATE_RANGE",
            )
        if requested_end == date.max:
            raise MarketDataError(
                "end is outside the supported inclusive provider range.",
                reason_code="INVALID_DATE_RANGE",
            )
        try:
            selected_basis = basis if isinstance(basis, DataBasis) else DataBasis(basis)
        except ValueError as error:
            raise MarketDataError(
                "Yahoo basis must be ADJUSTED_PRICE or PRICE_ONLY.",
                reason_code="UNKNOWN_DATA_BASIS",
                required={"basis": [DataBasis.ADJUSTED_PRICE.value, DataBasis.PRICE_ONLY.value]},
                observed={"basis": basis},
            ) from error
        if selected_basis not in {DataBasis.ADJUSTED_PRICE, DataBasis.PRICE_ONLY}:
            raise MarketDataError(
                "Yahoo cannot establish the requested data basis.",
                reason_code="UNKNOWN_DATA_BASIS",
                observed={"basis": selected_basis.value},
            )
        raw = self._download(symbol, requested_start, requested_end, selected_basis)
        return self._qualify(raw, requested_start, requested_end, selected_basis)

    def _download(
        self,
        symbol: str,
        start: date | None,
        end: date | None,
        basis: DataBasis,
    ) -> _RawYahooHistory:
        request: dict[str, Any] = {
            "interval": "1d",
            # Preserve both Close and Adj Close in the library-normalized provider frame.
            "auto_adjust": False,
            "back_adjust": False,
            "actions": True,
            "prepost": False,
            "repair": False,
            "keepna": True,
            "rounding": False,
            "raise_errors": True,
            "timeout": 10.0,
        }
        if start is None:
            request["period"] = "max"
        else:
            request["start"] = start.isoformat()
            # yfinance end is exclusive; the public PFL contract is inclusive.
            request["end"] = (end + timedelta(days=1)).isoformat() if end else None
        try:
            ticker = self._yf.Ticker(symbol)
            frame = ticker.history(**request)
            metadata = ticker.get_history_metadata() or {}
        except Exception as error:
            text = str(error).lower()
            reason = (
                "PROVIDER_THROTTLED"
                if "rate" in text or "thrott" in text or "too many requests" in text
                else "PROVIDER_FAILURE"
            )
            raise MarketDataError(
                f"Yahoo acquisition failed for {symbol!r}: {type(error).__name__}: {error}",
                reason_code=reason,
                observed={"provider": "YAHOO", "provider_symbol": symbol},
            ) from error
        if not isinstance(metadata, Mapping):
            raise MarketDataError(
                f"Yahoo returned malformed metadata for {symbol!r}.",
                reason_code="MALFORMED_PROVIDER_DATA",
            )
        try:
            metadata_snapshot = dict(metadata)
            rows = tuple((index, dict(row)) for index, row in frame.iterrows())
        except Exception as error:
            raise MarketDataError(
                f"Yahoo returned a malformed history frame for {symbol!r}.",
                reason_code="MALFORMED_PROVIDER_DATA",
            ) from error
        if not rows:
            raise MarketDataError(
                f"Yahoo returned no daily observations for {symbol!r}.",
                reason_code="NO_OBSERVATIONS",
                observed={"provider_symbol": symbol, "metadata_present": bool(metadata)},
            )
        return _RawYahooHistory(symbol, metadata_snapshot, rows, request)

    def _qualify(
        self,
        raw: _RawYahooHistory,
        requested_start: date | None,
        requested_end: date | None,
        basis: DataBasis,
    ) -> AcquiredHistory:
        metadata = raw.metadata
        provider_symbol = metadata.get("symbol")
        exchange = metadata.get("exchangeName") or metadata.get("fullExchangeName")
        asset_class = metadata.get("instrumentType")
        currency = metadata.get("currency")
        missing = [
            name
            for name, value in (
                ("symbol", provider_symbol),
                ("exchange_or_market", exchange),
                ("asset_class", asset_class),
            )
            if type(value) is not str or not value.strip()
        ]
        if missing or str(provider_symbol).upper() != raw.user_symbol.upper():
            raise MarketDataError(
                f"Yahoo identity for {raw.user_symbol!r} is ambiguous or unverified.",
                reason_code="IDENTITY_AMBIGUOUS",
                required={
                    "identity": "matching provider symbol, asset class, and exchange/market"
                },
                observed={
                    "missing_fields": missing,
                    "requested_symbol": raw.user_symbol,
                    "provider_symbol": provider_symbol,
                },
            )
        if str(asset_class).upper() not in _ASSET_CLASSES:
            raise MarketDataError(
                f"Yahoo asset class for {raw.user_symbol!r} is unknown or unverified.",
                reason_code="IDENTITY_AMBIGUOUS",
                required={"asset_class": sorted(_ASSET_CLASSES)},
                observed={"asset_class": asset_class},
            )
        if type(currency) is not str or not is_iso_4217(currency):
            raise MarketDataError(
                f"Yahoo currency for {raw.user_symbol!r} is missing or unqualified.",
                reason_code="CURRENCY_UNKNOWN",
                required={"currency": "uppercase ISO-4217 code"},
                observed={"currency": currency},
            )
        observations: list[MarketObservation] = []
        observed_timezones: set[str] = set()
        for raw_date, row in raw.rows:
            day, timezone_name = _calendar_date(raw_date)
            if timezone_name:
                observed_timezones.add(timezone_name)
            required_fields = {"Close", "Adj Close", "Dividends", "Stock Splits"}
            if not required_fields.issubset(row):
                raise MarketDataError(
                    "Yahoo history is missing required price or corporate-action evidence.",
                    reason_code="MALFORMED_PROVIDER_DATA",
                    required={"provider_fields": sorted(required_fields)},
                    observed={"provider_fields": sorted(str(key) for key in row)},
                )
            raw_close = _number(row["Close"], field="Close", day=day, positive=True)
            adjusted_close = _number(
                row["Adj Close"], field="Adj Close", day=day, positive=True
            )
            selected_value = adjusted_close if basis is DataBasis.ADJUSTED_PRICE else raw_close
            observations.append(
                MarketObservation(
                    day,
                    selected_value,
                    _number(row["Dividends"], field="Dividends", day=day),
                    _number(row["Stock Splits"], field="Stock Splits", day=day),
                    {"Close": raw_close, "Adj Close": adjusted_close},
                )
            )
        if len(observed_timezones) != 1:
            raise MarketDataError(
                f"Yahoo history for {raw.user_symbol!r} does not establish one exchange timezone.",
                reason_code="MALFORMED_PROVIDER_DATA",
                required={"observation_timezones": "exactly one timezone"},
                observed={"observation_timezones": sorted(observed_timezones)},
            )
        metadata_timezone = metadata.get("exchangeTimezoneName")
        if (
            type(metadata_timezone) is str
            and metadata_timezone
            and metadata_timezone not in observed_timezones
        ):
            raise MarketDataError(
                f"Yahoo observation timezone does not match exchange metadata for {raw.user_symbol!r}.",
                reason_code="MALFORMED_PROVIDER_DATA",
                required={"observation_timezone": metadata_timezone},
                observed={"observation_timezones": sorted(observed_timezones)},
            )
        try:
            library_version = version("yfinance")
        except PackageNotFoundError:
            library_version = str(getattr(self._yf, "__version__", "UNKNOWN"))
        canonical_asset_id = f"YAHOO:{str(exchange).upper()}:{str(provider_symbol).upper()}"
        provenance = {
            "connector": "portfolio_fragility.yahoo.YahooSource",
            "provider": "YAHOO",
            "library": "yfinance",
            "library_version": library_version,
            "request": dict(raw.request),
            "selected_field": "Adj Close" if basis is DataBasis.ADJUSTED_PRICE else "Close",
            "provider_frame_stage": "YFINANCE_NORMALIZED_NOT_WIRE_RAW",
            "provider_frame_limitation": (
                "yfinance sorts and de-duplicates Yahoo rows before returning the frame; "
                "this connector validates the returned frame but cannot attest to wire-raw ordering."
            ),
            "available_actions": ["Dividends", "Stock Splits"],
            "provider_metadata": {
                key: metadata[key] for key in _METADATA_FIELDS if key in metadata
            },
            "observation_timezones": sorted(observed_timezones),
            "date_normalization": "PROVIDER_CALENDAR_DATE",
            "requested_range_semantics": "START_INCLUSIVE_END_INCLUSIVE",
            "provider_range_semantics": "START_INCLUSIVE_END_EXCLUSIVE",
        }
        return AcquiredHistory(
            user_symbol=raw.user_symbol,
            canonical_asset_id=canonical_asset_id,
            provider="YAHOO",
            provider_symbol=str(provider_symbol),
            asset_class=str(asset_class).upper(),
            exchange_or_market=str(exchange),
            currency=currency,
            data_basis=basis,
            requested_start=requested_start,
            requested_end=requested_end,
            observations=tuple(observations),
            provenance=provenance,
        )


def fetch_history(
    symbol: str,
    *,
    provider: str = "yahoo",
    start: date | str | None = None,
    end: date | str | None = None,
    basis: DataBasis | str = DataBasis.ADJUSTED_PRICE,
    source: YahooSource | None = None,
) -> AcquiredHistory:
    """Fetch one qualified local history series without portfolio weights."""

    if type(provider) is not str or provider.lower() != "yahoo":
        raise MarketDataError(
            f"Unsupported local market-data provider {provider!r}.",
            reason_code="UNSUPPORTED_PROVIDER",
            required={"provider": "yahoo"},
        )
    return (source or YahooSource()).fetch(symbol, start=start, end=end, basis=basis)
