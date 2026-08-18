import contextlib
import io
import json
import math
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from portfolio_fragility.cli import main as cli_main
from portfolio_fragility.market_data import (
    AcquiredHistory,
    DataBasis,
    MarketDataError,
    MarketObservation,
    export_bundle,
    make_bundle,
)
from portfolio_fragility.yahoo import YahooSource, fetch_history


class FakeFrame:
    def __init__(self, rows):
        self.rows = rows

    def iterrows(self):
        yield from self.rows


class FakeTicker:
    def __init__(self, frame, metadata, failure=None):
        self.frame = frame
        self.metadata = metadata
        self.failure = failure
        self.requests = []

    def history(self, **kwargs):
        self.requests.append(kwargs)
        if self.failure is not None:
            raise self.failure
        return self.frame

    def get_history_metadata(self):
        return self.metadata


class FakeYFinance:
    __version__ = "test"

    def __init__(self, ticker):
        self.ticker = ticker
        self.symbols = []

    def Ticker(self, symbol):
        self.symbols.append(symbol)
        return self.ticker


def metadata(symbol="AAPL", currency="USD", exchange="NMS", asset_class="EQUITY"):
    return {
        "symbol": symbol,
        "currency": currency,
        "exchangeName": exchange,
        "fullExchangeName": "NasdaqGS",
        "instrumentType": asset_class,
        "timezone": "America/New_York",
        "firstTradeDate": 345479400,
    }


def rows(*dates, values=None):
    values = values or [100.0 + index for index in range(len(dates))]
    return [
        (
            datetime.combine(day, datetime.min.time(), tzinfo=timezone(timedelta(hours=-5))),
            {
                "Close": values[index],
                "Adj Close": values[index] * 0.9,
                "Dividends": 0.25 if index == 1 else 0.0,
                "Stock Splits": 4.0 if index == 2 else 0.0,
            },
        )
        for index, day in enumerate(dates)
    ]


def valid_source(symbol="AAPL", metadata_override=None, history_rows=None):
    ticker = FakeTicker(
        FakeFrame(history_rows or rows(date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))),
        metadata_override or metadata(symbol),
    )
    return YahooSource(FakeYFinance(ticker)), ticker


class YahooConnectorTests(unittest.TestCase):
    def assert_reason(self, expected, function):
        with self.assertRaises(MarketDataError) as raised:
            function()
        self.assertEqual(raised.exception.reason_code, expected)

    def test_optional_dependency_absent_is_typed(self):
        missing = ModuleNotFoundError("No module named yfinance", name="yfinance")
        with patch("portfolio_fragility.yahoo.importlib.import_module", side_effect=missing):
            self.assert_reason("OPTIONAL_DEPENDENCY_MISSING", YahooSource)

    def test_valid_adjusted_acquisition_records_exact_request_and_actions(self):
        source, ticker = valid_source()
        result = source.fetch("AAPL", start="2024-01-02", end="2024-01-04")
        self.assertEqual(result.canonical_asset_id, "YAHOO:NMS:AAPL")
        self.assertEqual(result.data_basis, DataBasis.ADJUSTED_PRICE)
        self.assertEqual(result.currency, "USD")
        self.assertEqual(result.observations[1].dividend, 0.25)
        self.assertEqual(result.observations[2].split_ratio, 4.0)
        request = ticker.requests[0]
        self.assertEqual(request["start"], "2024-01-02")
        self.assertEqual(request["end"], "2024-01-05")
        self.assertEqual(request["interval"], "1d")
        self.assertFalse(request["auto_adjust"])
        self.assertTrue(request["actions"])
        self.assertTrue(request["keepna"])
        self.assertFalse(request["repair"])
        self.assertFalse(request["back_adjust"])
        self.assertEqual(result.provenance["observation_timezones"], ("UTC-05:00",))
        self.assertEqual(result.provenance["selected_field"], "Adj Close")
        self.assertEqual(result.observations[0].value, 90.0)
        self.assertEqual(
            dict(result.observations[0].provider_values),
            {"Close": 100.0, "Adj Close": 90.0},
        )

    def test_price_mode_is_explicit_and_never_total_return(self):
        source, ticker = valid_source()
        result = source.fetch("AAPL", basis="PRICE_ONLY")
        self.assertEqual(result.data_basis, DataBasis.PRICE_ONLY)
        self.assertFalse(ticker.requests[0]["auto_adjust"])
        self.assertEqual(result.observations[0].value, 100.0)
        self.assertEqual(
            result.to_dict()["analytical_eligibility"]["reason_code"],
            "RETURN_BASIS_NOT_AUTHORIZED",
        )

    def test_unknown_basis_is_rejected(self):
        source, _ = valid_source()
        self.assert_reason("UNKNOWN_DATA_BASIS", lambda: source.fetch("AAPL", basis="MAGIC"))

    def test_identity_and_currency_fail_closed(self):
        source, _ = valid_source(metadata_override=metadata("OTHER"))
        self.assert_reason("IDENTITY_AMBIGUOUS", lambda: source.fetch("AAPL"))
        source, _ = valid_source(metadata_override=metadata(currency=None))
        self.assert_reason("CURRENCY_UNKNOWN", lambda: source.fetch("AAPL"))
        missing_exchange = metadata(exchange="")
        missing_exchange["fullExchangeName"] = ""
        source, _ = valid_source(metadata_override=missing_exchange)
        self.assert_reason("IDENTITY_AMBIGUOUS", lambda: source.fetch("AAPL"))

    def test_vuaa_requires_explicit_listing(self):
        source, _ = valid_source(symbol="VUAA", metadata_override=metadata("VUAA"))
        self.assert_reason("IDENTITY_AMBIGUOUS", lambda: source.fetch("VUAA"))
        source, _ = valid_source(
            symbol="VUAA.L", metadata_override=metadata("VUAA.L", "USD", "LSE", "ETF")
        )
        result = source.fetch("VUAA.L")
        self.assertEqual(result.canonical_asset_id, "YAHOO:LSE:VUAA.L")

    def test_empty_unknown_and_known_asset_are_distinct(self):
        ticker = FakeTicker(FakeFrame([]), {})
        source = YahooSource(FakeYFinance(ticker))
        self.assert_reason("NO_OBSERVATIONS", lambda: source.fetch("NOPE"))
        ticker = FakeTicker(FakeFrame([]), metadata())
        source = YahooSource(FakeYFinance(ticker))
        self.assert_reason("NO_OBSERVATIONS", lambda: source.fetch("AAPL"))

    def test_provider_failure_and_throttling_are_typed(self):
        ticker = FakeTicker(FakeFrame([]), {}, RuntimeError("network down"))
        self.assert_reason(
            "PROVIDER_FAILURE", lambda: YahooSource(FakeYFinance(ticker)).fetch("AAPL")
        )
        ticker = FakeTicker(FakeFrame([]), {}, RuntimeError("Too Many Requests"))
        self.assert_reason(
            "PROVIDER_THROTTLED", lambda: YahooSource(FakeYFinance(ticker)).fetch("AAPL")
        )

    def test_duplicate_unsorted_and_out_of_range_dates_are_rejected(self):
        duplicated = rows(date(2024, 1, 2), date(2024, 1, 2))
        source, _ = valid_source(history_rows=duplicated)
        self.assert_reason("DUPLICATE_DATE", lambda: source.fetch("AAPL"))
        unsorted = rows(date(2024, 1, 3), date(2024, 1, 2))
        source, _ = valid_source(history_rows=unsorted)
        self.assert_reason("UNSORTED_DATE", lambda: source.fetch("AAPL"))
        source, _ = valid_source(history_rows=rows(date(2024, 1, 1)))
        self.assert_reason(
            "MALFORMED_PROVIDER_DATA",
            lambda: source.fetch("AAPL", start="2024-01-02", end="2024-01-03"),
        )

    def test_non_finite_missing_and_nonpositive_values_are_rejected(self):
        for bad in (math.nan, math.inf, 0.0, -1.0):
            source, _ = valid_source(history_rows=rows(date(2024, 1, 2), values=[bad]))
            self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))
        source, _ = valid_source(
            history_rows=[(datetime(2024, 1, 2, tzinfo=timezone.utc), {"Dividends": 0, "Stock Splits": 0})]
        )
        self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))
        source, _ = valid_source(history_rows=rows(date(2024, 1, 2), values=[True]))
        self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))
        missing_actions = [
            (
                datetime(2024, 1, 2, tzinfo=timezone.utc),
                {"Close": 100.0, "Adj Close": 90.0},
            )
        ]
        source, _ = valid_source(history_rows=missing_actions)
        self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))

    def test_naive_provider_timestamp_is_rejected(self):
        source, _ = valid_source(
            history_rows=[
                (
                    datetime(2024, 1, 2),
                    {
                        "Close": 100.0,
                        "Adj Close": 90.0,
                        "Dividends": 0.0,
                        "Stock Splits": 0.0,
                    },
                )
            ]
        )
        self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))

    def test_behavior_bearing_provider_date_is_typed(self):
        class HostileDate:
            @property
            def date(self):
                raise RuntimeError("boom")

        source, _ = valid_source(
            history_rows=[
                (
                    HostileDate(),
                    {
                        "Close": 100.0,
                        "Adj Close": 90.0,
                        "Dividends": 0.0,
                        "Stock Splits": 0.0,
                    },
                )
            ]
        )
        self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))

    def test_date_range_validation_and_timezone_normalization(self):
        source, _ = valid_source()
        self.assert_reason(
            "INVALID_DATE_RANGE", lambda: source.fetch("AAPL", start="2024-01-01")
        )
        self.assert_reason(
            "INVALID_DATE_RANGE",
            lambda: source.fetch("AAPL", start="2024-01-04", end="2024-01-02"),
        )
        result = source.fetch("AAPL")
        self.assertEqual(result.observations[0].date, date(2024, 1, 2))

    def test_deterministic_export_sorts_assets_and_separates_timestamp(self):
        first_source, _ = valid_source()
        second_source, _ = valid_source(
            symbol="SPY", metadata_override=metadata("SPY", "USD", "PCX", "ETF")
        )
        first = first_source.fetch("AAPL")
        second = second_source.fetch("SPY")
        clock = lambda: datetime(2026, 8, 19, 10, 30, tzinfo=timezone.utc)
        bundle = make_bundle((second, first), clock=clock)
        self.assertEqual(bundle.to_json(), bundle.to_json())
        payload = json.loads(bundle.to_json())
        self.assertEqual(payload["schema_version"], "pfl-data/0.1.0")
        self.assertEqual(payload["operation"], "fetch")
        self.assertEqual(payload["status"], "OK")
        self.assertEqual(payload["generated_at"], "2026-08-19T10:30:00Z")
        self.assertEqual(
            [item["provider_symbol"] for item in payload["data"]["assets"]], ["AAPL", "SPY"]
        )
        self.assertEqual(len(payload["data_digest_sha256"]), 64)
        self.assertFalse(payload["data"]["portfolio_weights_transmitted"])

    def test_acquisition_result_snapshots_nested_provenance(self):
        source, _ = valid_source()
        result = source.fetch("AAPL")
        before = result.to_dict()
        with self.assertRaises(TypeError):
            result.provenance["request"]["interval"] = "1h"
        self.assertEqual(before, result.to_dict())

    def test_public_models_reject_open_or_behavior_bearing_values(self):
        self.assert_reason(
            "INVALID_ACQUISITION_RESULT",
            lambda: MarketObservation(
                "2024-01-02", 100.0, 0.0, 0.0, {"Close": 100.0}
            ),
        )
        source, _ = valid_source()
        acquired = source.fetch("AAPL")

        class BehaviorBearingHistory(AcquiredHistory):
            def to_dict(self):
                raise RuntimeError("boom")

        forged = BehaviorBearingHistory(
            acquired.user_symbol,
            acquired.canonical_asset_id,
            acquired.provider,
            acquired.provider_symbol,
            acquired.asset_class,
            acquired.exchange_or_market,
            acquired.currency,
            acquired.data_basis,
            acquired.requested_start,
            acquired.requested_end,
            acquired.observations,
            acquired.to_dict()["provenance"],
        )
        self.assert_reason(
            "INVALID_ACQUISITION_RESULT",
            lambda: make_bundle(
                (forged,), clock=lambda: datetime(2026, 8, 19, tzinfo=timezone.utc)
            ),
        )

        class HostileMapping(dict):
            def items(self):
                raise RuntimeError("boom")

        self.assert_reason(
            "INVALID_ACQUISITION_RESULT",
            lambda: MarketObservation(
                date(2024, 1, 2), 100.0, 0.0, 0.0, HostileMapping(Close=100.0)
            ),
        )

        class HostileList(list):
            def __iter__(self):
                raise RuntimeError("boom")

        hostile_provenance = acquired.to_dict()["provenance"]
        hostile_provenance["hostile"] = HostileList([1])
        self.assert_reason(
            "INVALID_ACQUISITION_RESULT",
            lambda: AcquiredHistory(
                acquired.user_symbol,
                acquired.canonical_asset_id,
                acquired.provider,
                acquired.provider_symbol,
                acquired.asset_class,
                acquired.exchange_or_market,
                acquired.currency,
                acquired.data_basis,
                acquired.requested_start,
                acquired.requested_end,
                acquired.observations,
                hostile_provenance,
            ),
        )

    def test_unknown_asset_class_and_mixed_timezones_fail_closed(self):
        source, _ = valid_source(metadata_override=metadata(asset_class="GARBAGE"))
        self.assert_reason("IDENTITY_AMBIGUOUS", lambda: source.fetch("AAPL"))
        mixed = rows(date(2024, 1, 2), date(2024, 1, 3))
        mixed[1] = (
            datetime(2024, 1, 3, tzinfo=timezone(timedelta(hours=9))),
            mixed[1][1],
        )
        source, _ = valid_source(history_rows=mixed)
        self.assert_reason("MALFORMED_PROVIDER_DATA", lambda: source.fetch("AAPL"))

    def test_export_refuses_overwrite(self):
        source, _ = valid_source()
        bundle = make_bundle(
            (source.fetch("AAPL"),),
            clock=lambda: datetime(2026, 8, 19, tzinfo=timezone.utc),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "portfolio.pfl-data.json"
            self.assertEqual(export_bundle(bundle, path), path)
            self.assert_reason("OUTPUT_EXISTS", lambda: export_bundle(bundle, path))
            self.assert_reason("INVALID_OUTPUT", lambda: export_bundle(bundle, 7))

    def test_fetch_api_rejects_unknown_provider(self):
        self.assert_reason("UNSUPPORTED_PROVIDER", lambda: fetch_history("AAPL", provider="other"))

    def test_cli_success_requires_no_portfolio_or_weights(self):
        source, _ = valid_source()
        result = source.fetch("AAPL")
        output = io.StringIO()
        with patch("portfolio_fragility.cli.fetch_history", return_value=result) as fetch:
            with contextlib.redirect_stdout(output):
                code = cli_main(["fetch", "AAPL", "--format", "json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["data"]["assets"][0]["user_symbol"], "AAPL")
        self.assertNotIn("portfolio", fetch.call_args.kwargs)
        self.assertNotIn("weight", fetch.call_args.kwargs)

    def test_cli_typed_failure(self):
        error = MarketDataError("provider unavailable", reason_code="PROVIDER_FAILURE")
        output = io.StringIO()
        with patch("portfolio_fragility.cli.fetch_history", side_effect=error):
            with contextlib.redirect_stdout(output):
                code = cli_main(["fetch", "AAPL", "--format", "json"])
        payload = json.loads(output.getvalue())
        self.assertEqual(code, 1)
        self.assertEqual(payload["status"], "UNAVAILABLE")
        self.assertEqual(payload["error"]["reason_code"], "PROVIDER_FAILURE")


if __name__ == "__main__":
    unittest.main()
