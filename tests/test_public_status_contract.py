import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from portfolio_fragility import PortfolioInputError, analyze, replay, stress, validate
from portfolio_fragility.cli import main as cli_main


ROOT = Path(__file__).parents[1]
DATA = ROOT / "src" / "portfolio_fragility" / "example_data"
PORTFOLIO = DATA / "portfolio.csv"
HISTORY = DATA / "history.csv"
SHOCKS = DATA / "stress.json"
AUTHORITATIVE_SECTIONS = (
    "portfolio",
    "concentration",
    "risk",
    "clusters",
    "drawdown",
    "replay",
    "stress",
    "counterfactuals",
)


class PublicStatusContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.temp_path = Path(self.temporary.name)
        self.negative_portfolio = self.temp_path / "negative.csv"
        self.negative_portfolio.write_text(
            "asset,weight\nALPHA,-1\nBETA,1\nDEFENSIVE,1\n",
            encoding="utf-8",
        )
        self.invalid_shocks = self.temp_path / "invalid-shocks.json"
        self.invalid_shocks.write_text(
            '{"ALPHA":-1.1,"BETA":-0.1,"DEFENSIVE":-0.1}',
            encoding="utf-8",
        )

    def invoke(self, *arguments: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli_main(list(arguments))
        return code, stdout.getvalue(), stderr.getvalue()

    def assert_status_invariant(self, payload: dict) -> None:
        structural_sections = [
            name
            for name in (*AUTHORITATIVE_SECTIONS, "validation")
            if isinstance(payload.get(name), dict)
            and payload[name].get("reason_code") == "INVALID_INPUT"
        ]
        if structural_sections:
            self.assertNotEqual(payload["status"], "OK", structural_sections)
        if payload["status"] == "OK":
            self.assertEqual(structural_sections, [])
        json.dumps(payload, allow_nan=False, sort_keys=True)

    def structural_result_cases(self):
        return {
            "analyze": lambda: analyze(
                PORTFOLIO,
                history=HISTORY,
                reporting_currency="USD",
                price_only_opt_in_asset_ids=("UNKNOWN",),
            ),
            "validate": lambda: validate(
                PORTFOLIO,
                history=HISTORY,
                reporting_currency="USD",
                price_only_opt_in_asset_ids=("UNKNOWN",),
            ),
            "replay": lambda: replay(
                PORTFOLIO,
                HISTORY,
                "COVID_CRASH",
                reporting_currency="USD",
                price_only_opt_in_asset_ids=("UNKNOWN",),
            ),
            "stress": lambda: stress(
                PORTFOLIO,
                self.invalid_shocks,
                reporting_currency="USD",
            ),
        }

    def structural_cli_cases(self):
        common = ["--reporting-currency", "USD"]
        return {
            "analyze": [
                "analyze",
                str(PORTFOLIO),
                "--history",
                str(HISTORY),
                *common,
                "--price-only-opt-in",
                "UNKNOWN",
            ],
            "validate": [
                "validate",
                str(PORTFOLIO),
                "--history",
                str(HISTORY),
                *common,
                "--price-only-opt-in",
                "UNKNOWN",
            ],
            "replay": [
                "replay",
                str(PORTFOLIO),
                "--history",
                str(HISTORY),
                "--episode",
                "COVID_CRASH",
                *common,
                "--price-only-opt-in",
                "UNKNOWN",
            ],
            "stress": [
                "stress",
                str(PORTFOLIO),
                "--shocks",
                str(self.invalid_shocks),
                *common,
            ],
        }

    def test_structural_invalid_input_dominates_ok_for_every_public_operation(self):
        for operation, callback in self.structural_result_cases().items():
            with self.subTest(operation=operation):
                payload = callback().to_dict()
                self.assertEqual(payload["operation"], operation)
                self.assertEqual(payload["status"], "UNAVAILABLE")
                self.assert_status_invariant(payload)

    def test_cli_exit_json_and_human_follow_the_same_status_for_every_operation(self):
        api_cases = self.structural_result_cases()
        for operation, arguments in self.structural_cli_cases().items():
            expected = api_cases[operation]().to_dict()
            with self.subTest(operation=operation, mode="json"):
                code, output, error = self.invoke(*arguments, "--format", "json")
                self.assertEqual((code, error), (1, ""))
                payload = json.loads(output)
                self.assertEqual(payload, expected)
                self.assert_status_invariant(payload)
            with self.subTest(operation=operation, mode="human"):
                code, output, error = self.invoke(*arguments)
                self.assertEqual((code, error), (1, ""))
                self.assertIn("Status: UNAVAILABLE", output)

    def test_malformed_local_inputs_are_typed_and_cli_never_exits_success(self):
        malformed_portfolio = self.temp_path / "portfolio.json"
        malformed_history = self.temp_path / "history.csv"
        malformed_fx = self.temp_path / "fx.json"
        malformed_shocks = self.temp_path / "shocks.json"
        malformed_portfolio.write_text("{", encoding="utf-8")
        malformed_history.write_text('asset,date\nA,"2024-01-01\n', encoding="utf-8")
        malformed_fx.write_bytes(b"\xff\xfe")
        malformed_shocks.write_text("{", encoding="utf-8")

        common = ["--reporting-currency", "USD"]
        cases = (
            (
                lambda: analyze(malformed_portfolio, reporting_currency="USD"),
                ["analyze", str(malformed_portfolio), *common],
            ),
            (
                lambda: validate(malformed_portfolio, reporting_currency="USD"),
                ["validate", str(malformed_portfolio), *common],
            ),
            (
                lambda: replay(
                    malformed_portfolio,
                    HISTORY,
                    "COVID_CRASH",
                    reporting_currency="USD",
                ),
                [
                    "replay",
                    str(malformed_portfolio),
                    "--history",
                    str(HISTORY),
                    "--episode",
                    "COVID_CRASH",
                    *common,
                ],
            ),
            (
                lambda: stress(malformed_portfolio, SHOCKS, reporting_currency="USD"),
                ["stress", str(malformed_portfolio), "--shocks", str(SHOCKS), *common],
            ),
            (
                lambda: analyze(
                    PORTFOLIO,
                    history=malformed_history,
                    reporting_currency="USD",
                ),
                ["analyze", str(PORTFOLIO), "--history", str(malformed_history), *common],
            ),
            (
                lambda: validate(
                    PORTFOLIO,
                    history=malformed_history,
                    reporting_currency="USD",
                ),
                ["validate", str(PORTFOLIO), "--history", str(malformed_history), *common],
            ),
            (
                lambda: replay(
                    PORTFOLIO,
                    malformed_history,
                    "COVID_CRASH",
                    reporting_currency="USD",
                ),
                [
                    "replay",
                    str(PORTFOLIO),
                    "--history",
                    str(malformed_history),
                    "--episode",
                    "COVID_CRASH",
                    *common,
                ],
            ),
            (
                lambda: analyze(
                    PORTFOLIO,
                    history=HISTORY,
                    fx=malformed_fx,
                    reporting_currency="USD",
                ),
                [
                    "analyze",
                    str(PORTFOLIO),
                    "--history",
                    str(HISTORY),
                    "--fx",
                    str(malformed_fx),
                    *common,
                ],
            ),
            (
                lambda: validate(
                    PORTFOLIO,
                    history=HISTORY,
                    fx=malformed_fx,
                    reporting_currency="USD",
                ),
                [
                    "validate",
                    str(PORTFOLIO),
                    "--history",
                    str(HISTORY),
                    "--fx",
                    str(malformed_fx),
                    *common,
                ],
            ),
            (
                lambda: replay(
                    PORTFOLIO,
                    HISTORY,
                    "COVID_CRASH",
                    reporting_currency="USD",
                    fx=malformed_fx,
                ),
                [
                    "replay",
                    str(PORTFOLIO),
                    "--history",
                    str(HISTORY),
                    "--fx",
                    str(malformed_fx),
                    "--episode",
                    "COVID_CRASH",
                    *common,
                ],
            ),
            (
                lambda: stress(PORTFOLIO, malformed_shocks, reporting_currency="USD"),
                ["stress", str(PORTFOLIO), "--shocks", str(malformed_shocks), *common],
            ),
        )
        for api_call, arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(PortfolioInputError):
                    api_call()
                code, output, error = self.invoke(*arguments, "--format", "json")
                self.assertEqual((code, error), (2, ""))
                payload = json.loads(output)
                self.assertEqual(payload["status"], "UNAVAILABLE")
                self.assert_status_invariant(payload)

    def test_valid_and_partial_results_preserve_existing_success_semantics(self):
        cases = {
            "analyze_partial": analyze(PORTFOLIO, reporting_currency="USD"),
            "validate_partial": validate(PORTFOLIO, reporting_currency="USD"),
            "analyze_valid": analyze(
                PORTFOLIO,
                history=HISTORY,
                reporting_currency="USD",
            ),
            "validate_valid": validate(
                PORTFOLIO,
                history=HISTORY,
                reporting_currency="USD",
            ),
            "replay_valid": replay(
                PORTFOLIO,
                HISTORY,
                "COVID_CRASH",
                reporting_currency="USD",
            ),
            "stress_valid": stress(PORTFOLIO, SHOCKS, reporting_currency="USD"),
        }
        for name, result in cases.items():
            with self.subTest(name=name):
                payload = result.to_dict()
                self.assertEqual(payload["status"], "OK")
                self.assert_status_invariant(payload)
        self.assertEqual(cases["analyze_partial"].risk["reason_code"], "DATA_NOT_SUPPLIED")
        self.assertEqual(cases["validate_partial"].risk["reason_code"], "DATA_NOT_SUPPLIED")


if __name__ == "__main__":
    unittest.main()
