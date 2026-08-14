import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from portfolio_fragility import PortfolioInputError, analyze, stress, validate
from portfolio_fragility.cli import main as cli_main


ROOT = Path(__file__).parents[1]
DATA = ROOT / "src" / "portfolio_fragility" / "example_data"
PORTFOLIO = DATA / "portfolio.csv"
HISTORY = DATA / "history.csv"
SHOCKS = DATA / "stress.json"
RESULT_SECTIONS = {
    "portfolio",
    "concentration",
    "risk",
    "clusters",
    "drawdown",
    "replay",
    "stress",
    "counterfactuals",
}


class AcceptanceRemediationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.temp_path = Path(self.temporary.name)

    def invoke(self, *arguments: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli_main(list(arguments))
        return code, stdout.getvalue(), stderr.getvalue()

    def assert_typed_input_failure(self, callback) -> PortfolioInputError:
        with self.assertRaises(PortfolioInputError) as raised:
            callback()
        error = raised.exception
        self.assertEqual(error.reason_code, "INVALID_INPUT")
        json.dumps(error.to_dict(), allow_nan=False, sort_keys=True)
        return error

    def test_m01_malformed_csv_is_rejected_on_every_shared_public_path(self):
        malformed_paths = []
        for name in ("portfolio.csv", "history.csv", "fx.csv"):
            path = self.temp_path / name
            path.write_text('asset,weight\nA,"1\n', encoding="utf-8")
            malformed_paths.append(path)

        with patch("portfolio_fragility.api.normalize_weights") as calculation:
            error = self.assert_typed_input_failure(
                lambda: analyze(malformed_paths[0], reporting_currency="USD")
            )
            calculation.assert_not_called()
        self.assertIn("Malformed CSV", str(error))

        for supplied in (
            {"history": malformed_paths[1]},
            {"history": HISTORY, "fx": malformed_paths[2]},
        ):
            with self.subTest(supplied=supplied):
                error = self.assert_typed_input_failure(
                    lambda supplied=supplied: analyze(
                        PORTFOLIO,
                        reporting_currency="USD",
                        **supplied,
                    )
                )
                self.assertIn("Malformed CSV", str(error))

    def test_m01_invalid_utf8_is_typed_for_csv_and_json_public_inputs(self):
        paths = []
        for name in ("portfolio.csv", "portfolio.json", "history.json", "fx.json", "shocks.json"):
            path = self.temp_path / name
            path.write_bytes(b"\xff\xfe")
            paths.append(path)

        calls = (
            lambda: analyze(paths[0], reporting_currency="USD"),
            lambda: analyze(paths[1], reporting_currency="USD"),
            lambda: analyze(PORTFOLIO, history=paths[2], reporting_currency="USD"),
            lambda: analyze(PORTFOLIO, history=HISTORY, fx=paths[3], reporting_currency="USD"),
            lambda: stress(PORTFOLIO, paths[4], reporting_currency="USD"),
        )
        for callback in calls:
            with self.subTest(callback=callback):
                error = self.assert_typed_input_failure(callback)
                self.assertIn("Invalid UTF-8 text encoding", str(error))

    def assert_full_error_envelope(self, output: str, operation: str, section: str) -> dict:
        payload = json.loads(output)
        json.dumps(payload, allow_nan=False, sort_keys=True)
        self.assertEqual(payload["schema_version"], "pfl-result/0.1.0")
        self.assertEqual(payload["methodology_version"], "pfl-methodology/0.1.0")
        self.assertEqual(payload["scenario_registry_version"], "pfl-scenario-registry/0.1.0")
        self.assertEqual(payload["operation"], operation)
        self.assertEqual(payload["status"], "UNAVAILABLE")
        self.assertTrue(RESULT_SECTIONS.issubset(payload))
        self.assertIn("availability", payload)
        self.assertEqual(payload[section]["reason_code"], "INVALID_INPUT")
        return payload

    def test_m02_json_argument_and_runtime_errors_share_full_result_contract(self):
        missing_arguments = (
            "stress",
            str(PORTFOLIO),
            "--reporting-currency",
            "USD",
            "--format",
            "json",
        )
        first = self.invoke(*missing_arguments)
        second = self.invoke(*missing_arguments)
        self.assertEqual(first, second)
        self.assertEqual((first[0], first[2]), (2, ""))
        argument_payload = self.assert_full_error_envelope(first[1], "stress", "stress")
        self.assertIn("--shocks", argument_payload["stress"]["message"])

        code, output, error = self.invoke(
            "analyze", str(PORTFOLIO), "--format", "json"
        )
        self.assertEqual((code, error), (2, ""))
        runtime_payload = self.assert_full_error_envelope(output, "analyze", "portfolio")
        self.assertEqual(set(argument_payload), set(runtime_payload))

    def test_m03_bare_string_never_authorizes_price_only_history(self):
        for operation in (analyze, validate):
            for malformed in ("B", "AB"):
                with self.subTest(operation=operation.__name__, malformed=malformed):
                    result = operation(
                        PORTFOLIO,
                        history=HISTORY,
                        reporting_currency="USD",
                        price_only_opt_in_asset_ids=malformed,
                    )
                    self.assertEqual(result.risk["reason_code"], "INVALID_INPUT")
                    self.assertEqual(result.risk["observed"]["container_type"], "str")
                    self.assertNotIn("history", result.portfolio)
                    if operation is validate:
                        self.assertEqual(result.status, "UNAVAILABLE")
                        self.assertEqual(result.to_dict()["validation"]["status"], "UNAVAILABLE")

        price_history = [
            {
                "asset": "B",
                "date": day,
                "value": value,
                "currency": "USD",
                "return_basis": "PRICE_RETURN_SPLIT_ADJUSTED",
                "source": "TEST",
                "provenance": "LOCAL",
            }
            for day, value in (
                ("2024-01-02", 100),
                ("2024-01-03", 101),
                ("2024-01-04", 102),
            )
        ]
        allowed = analyze(
            {"B": 1},
            history=price_history,
            reporting_currency="USD",
            price_only_opt_in_asset_ids=("B",),
        )
        self.assertNotEqual(allowed.risk.get("reason_code"), "INVALID_INPUT")
        self.assertEqual(allowed.portfolio["history"]["status"], "OK")
        self.assertIn("PRICE_RETURN_ONLY", allowed.portfolio["history"]["quality_flags"])

    def test_m03_validate_never_overwrites_structural_failure_without_history(self):
        malformed_containers = (
            "B",
            b"B",
            {"B"},
            {"B": True},
            None,
            1,
            (1,),
            [None],
            ("B", 1),
        )
        for malformed in malformed_containers:
            with self.subTest(malformed=malformed):
                result = validate(
                    {"B": 1},
                    reporting_currency="USD",
                    price_only_opt_in_asset_ids=malformed,
                )
                payload = result.to_dict()
                self.assertEqual(result.status, "UNAVAILABLE")
                self.assertEqual(payload["validation"]["status"], "UNAVAILABLE")
                self.assertEqual(payload["validation"]["reason_code"], "INVALID_INPUT")
                self.assertEqual(payload["validation"]["history"], "NOT_SUPPLIED")
                for section in (result.risk, result.clusters, result.drawdown):
                    self.assertEqual(section["status"], result.status)
                    self.assertEqual(
                        section["reason_code"], payload["validation"]["reason_code"]
                    )
                    self.assertEqual(section["message"], payload["validation"]["message"])
                json.dumps(payload, allow_nan=False, sort_keys=True)

        invalid_portfolio = validate(
            {"A": -1, "B": 2},
            reporting_currency="USD",
        ).to_dict()
        self.assertEqual(invalid_portfolio["status"], "UNAVAILABLE")
        self.assertEqual(invalid_portfolio["validation"]["status"], "UNAVAILABLE")
        self.assertEqual(invalid_portfolio["validation"]["portfolio"], "INVALID")
        self.assertEqual(
            invalid_portfolio["validation"]["reason_code"],
            invalid_portfolio["portfolio"]["reason_code"],
        )

    def test_m03_valid_and_absent_consent_preserve_validation_success(self):
        for consent in ((), ("B",), ["B"]):
            with self.subTest(consent=consent):
                result = validate(
                    {"B": 1},
                    reporting_currency="USD",
                    price_only_opt_in_asset_ids=consent,
                )
                self.assertEqual(result.status, "OK")
                self.assertEqual(result.to_dict()["validation"]["status"], "OK")
                self.assertEqual(result.risk["reason_code"], "DATA_NOT_SUPPLIED")

        price_history = [
            {
                "asset": "B",
                "date": day,
                "value": value,
                "currency": "USD",
                "return_basis": "PRICE_RETURN_SPLIT_ADJUSTED",
                "source": "TEST",
                "provenance": "LOCAL",
            }
            for day, value in (
                ("2024-01-02", 100),
                ("2024-01-03", 101),
                ("2024-01-04", 102),
            )
        ]
        with_history = validate(
            {"B": 1},
            history=price_history,
            reporting_currency="USD",
            price_only_opt_in_asset_ids=["B"],
        )
        self.assertEqual(with_history.status, "OK")
        self.assertEqual(with_history.to_dict()["validation"]["status"], "OK")
        self.assertIn("PRICE_RETURN_ONLY", with_history.portfolio["history"]["quality_flags"])

    def test_m03_cli_validation_status_is_strict_and_matches_api(self):
        api_payload = validate(
            PORTFOLIO,
            history=HISTORY,
            reporting_currency="USD",
            price_only_opt_in_asset_ids=("UNKNOWN",),
        ).to_dict()
        code, output, error = self.invoke(
            "validate",
            str(PORTFOLIO),
            "--history",
            str(HISTORY),
            "--reporting-currency",
            "USD",
            "--price-only-opt-in",
            "UNKNOWN",
            "--format",
            "json",
        )
        self.assertEqual((code, error), (1, ""))
        cli_payload = json.loads(output)
        self.assertEqual(cli_payload, api_payload)
        self.assertEqual(cli_payload["status"], "UNAVAILABLE")
        self.assertEqual(cli_payload["validation"]["reason_code"], "INVALID_INPUT")
        json.dumps(cli_payload, allow_nan=False, sort_keys=True)

        code, human, error = self.invoke(
            "validate",
            str(PORTFOLIO),
            "--history",
            str(HISTORY),
            "--reporting-currency",
            "USD",
            "--price-only-opt-in",
            "UNKNOWN",
        )
        self.assertEqual((code, error), (1, ""))
        self.assertIn("Status: UNAVAILABLE", human)
        self.assertIn("Validation: UNAVAILABLE/INVALID_INPUT", human)

        code, output, error = self.invoke(
            "validate",
            str(PORTFOLIO),
            "--price-only-opt-in",
            "--format",
            "json",
        )
        self.assertEqual((code, error), (2, ""))
        malformed_cli = json.loads(output)
        self.assertEqual(malformed_cli["status"], "UNAVAILABLE")
        self.assertEqual(malformed_cli["portfolio"]["reason_code"], "INVALID_INPUT")
        json.dumps(malformed_cli, allow_nan=False, sort_keys=True)

    def test_m04_human_portfolio_failure_includes_json_reason_and_message(self):
        portfolio = self.temp_path / "negative.csv"
        portfolio.write_text("asset,weight\nA,-1\nB,2\n", encoding="utf-8")
        human = self.invoke(
            "analyze", str(portfolio), "--reporting-currency", "USD"
        )
        machine = self.invoke(
            "analyze",
            str(portfolio),
            "--reporting-currency",
            "USD",
            "--format",
            "json",
        )
        self.assertEqual((human[0], human[2]), (1, ""))
        self.assertEqual((machine[0], machine[2]), (1, ""))
        payload = json.loads(machine[1])
        reason = payload["portfolio"]["reason_code"]
        message = payload["portfolio"]["message"]
        self.assertEqual(reason, "UNSUPPORTED_PORTFOLIO")
        self.assertIn(f"Portfolio: UNAVAILABLE/{reason}", human[1])
        self.assertIn(message, human[1])


if __name__ == "__main__":
    unittest.main()
