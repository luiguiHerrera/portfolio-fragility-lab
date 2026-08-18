import contextlib
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import portfolio_fragility
from portfolio_fragility import (
    AnalysisResult,
    PortfolioInputError,
    analyze,
    replay,
    stress,
    validate,
)
from portfolio_fragility.cli import main as cli_main


ROOT = Path(__file__).parents[1]
DATA = ROOT / "src" / "portfolio_fragility" / "example_data"
PORTFOLIO = DATA / "portfolio.csv"
HISTORY = DATA / "history.csv"
SHOCKS = DATA / "stress.json"


class PublicApiTests(unittest.TestCase):
    def test_public_import_surface_is_intentional(self):
        self.assertEqual(
            portfolio_fragility.__all__,
            [
                "AnalysisResult",
                "AcquiredHistory",
                "DataBasis",
                "MarketDataBundle",
                "MarketDataError",
                "PortfolioInputError",
                "YahooSource",
                "analyze",
                "export_bundle",
                "fetch_history",
                "make_bundle",
                "replay",
                "stress",
                "validate",
            ],
        )
        self.assertFalse(hasattr(portfolio_fragility, "SeriesBinding"))

    def test_mapping_common_path_and_result_snapshot_safety(self):
        result = analyze({"B": 40, "A": 60}, reporting_currency="USD")
        self.assertIsInstance(result, AnalysisResult)
        self.assertEqual(result.status, "OK")
        self.assertEqual(result.portfolio["asset_ids"], ["A", "B"])
        first = result.portfolio
        first["asset_ids"][0] = "FORGED"
        self.assertEqual(result.portfolio["asset_ids"], ["A", "B"])
        with self.assertRaises(AttributeError):
            result._canonical_json = "{}"

    def test_full_analysis_is_deterministic_strict_json(self):
        first = analyze(PORTFOLIO, history=HISTORY, reporting_currency="USD")
        second = analyze(PORTFOLIO, history=HISTORY, reporting_currency="USD")
        self.assertEqual(first.to_json(indent=None), second.to_json(indent=None))
        decoded = json.loads(first.to_json())
        self.assertEqual(decoded["schema_version"], "pfl-result/0.1.0")
        self.assertEqual(decoded["risk"]["status"], "OK")
        self.assertEqual(decoded["clusters"]["cluster_count"], 2)
        json.dumps(decoded, allow_nan=False)

    def test_historical_replay_and_stress_are_explicit(self):
        replay_result = replay(
            PORTFOLIO,
            HISTORY,
            "COVID_CRASH",
            reporting_currency="USD",
        )
        stress_result = stress(PORTFOLIO, SHOCKS, reporting_currency="USD")
        self.assertEqual(replay_result.replay["semantics"], "HISTORICAL_REPLAY")
        self.assertEqual(stress_result.stress["semantics"], "HYPOTHETICAL_STRESS")
        self.assertIn("not a forecast", stress_result.stress["required_disclosure"])

    def test_validate_does_not_require_risk_minimum(self):
        short_history = [
            {
                "asset": "A",
                "date": day,
                "value": value,
                "currency": "USD",
                "return_basis": "TOTAL_RETURN",
                "source": "TEST",
                "provenance": "TEST_LOCAL",
            }
            for day, value in (("2024-01-02", 100), ("2024-01-03", 101))
        ]
        result = validate(
            {"A": 1},
            history=short_history,
            reporting_currency="USD",
        )
        self.assertEqual(result.status, "OK")
        self.assertEqual(result.to_dict()["validation"]["history"], "OK")
        self.assertEqual(result.risk["reason_code"], "INSUFFICIENT_OBSERVATIONS")

    def test_dataframe_like_inputs_are_not_implicitly_executed(self):
        class FakeDataFrame:
            def to_dict(self, *args, **kwargs):
                raise AssertionError("behavior-bearing conversion must not run")

        with self.assertRaises(PortfolioInputError):
            analyze(FakeDataFrame(), reporting_currency="USD")

    def test_no_network_is_used(self):
        with patch.object(socket, "socket", side_effect=AssertionError("network attempted")):
            result = analyze(PORTFOLIO, history=HISTORY, reporting_currency="USD")
        self.assertEqual(result.status, "OK")


class LocalInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.temp_path = Path(self.temporary.name)

    def write(self, name: str, text: str) -> Path:
        path = self.temp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_portfolio_csv_and_json_have_semantic_parity(self):
        csv_path = self.write("portfolio.csv", "asset,weight\nB,40\nA,60\n")
        json_path = self.write("portfolio.json", '{"B":40,"A":60}')
        csv_result = analyze(csv_path, reporting_currency="USD")
        json_result = analyze(json_path, reporting_currency="USD")
        self.assertEqual(csv_result.to_dict(), json_result.to_dict())

    def test_embedded_reporting_currency_is_supported_and_mismatch_rejected(self):
        path = self.write(
            "portfolio.json",
            '{"reporting_currency":"USD","holdings":[{"asset":"A","weight":1}]}',
        )
        self.assertEqual(analyze(path).portfolio["reporting_currency"], "USD")
        with self.assertRaisesRegex(PortfolioInputError, "mismatch"):
            analyze(path, reporting_currency="EUR")

    def test_malformed_ambiguous_duplicate_and_missing_currency_fail(self):
        malformed = self.write("bad.json", "{")
        ambiguous = self.write("ambiguous.csv", "ticker,allocation\nA,1\n")
        duplicate = self.write("duplicate.csv", "asset,weight\nA,0.5\nA,0.5\n")
        cases = (malformed, ambiguous, duplicate)
        for path in cases:
            with self.subTest(path=path), self.assertRaises(PortfolioInputError):
                analyze(path, reporting_currency="USD")
        with self.assertRaisesRegex(PortfolioInputError, "required"):
            analyze({"A": 1})

    def test_invalid_weights_return_typed_results(self):
        negative = analyze({"A": -1, "B": 2}, reporting_currency="USD")
        zero = analyze({"A": 0}, reporting_currency="USD")
        self.assertEqual(negative.portfolio["reason_code"], "UNSUPPORTED_PORTFOLIO")
        self.assertEqual(zero.portfolio["reason_code"], "INVALID_INPUT")

    def test_identity_currency_and_basis_mismatch_fail_closed(self):
        base = json.loads(
            json.dumps(
                [
                    {
                        "asset": "B",
                        "date": "2024-01-02",
                        "value": 100,
                        "currency": "EUR",
                        "return_basis": "PRICE_RETURN_SPLIT_ADJUSTED",
                        "source": "TEST",
                        "provenance": "LOCAL",
                    },
                    {
                        "asset": "B",
                        "date": "2024-01-03",
                        "value": 101,
                        "currency": "EUR",
                        "return_basis": "PRICE_RETURN_SPLIT_ADJUSTED",
                        "source": "TEST",
                        "provenance": "LOCAL",
                    },
                ]
            )
        )
        with self.assertRaisesRegex(PortfolioInputError, "missing portfolio assets"):
            analyze({"A": 1}, history=base, reporting_currency="USD")
        portfolio = [
            {
                "asset": "B",
                "weight": 1,
                "currency": "USD",
                "return_basis": "TOTAL_RETURN",
            }
        ]
        with self.assertRaisesRegex(PortfolioInputError, "Declared currency"):
            analyze(portfolio, history=base, reporting_currency="USD")

    def test_mixed_basis_requires_explicit_opt_in_and_fx(self):
        rows = []
        for asset, basis in (("A", "TOTAL_RETURN"), ("B", "PRICE_RETURN_SPLIT_ADJUSTED")):
            for day, value in (("2024-01-02", 100), ("2024-01-03", 101)):
                rows.append(
                    {
                        "asset": asset,
                        "date": day,
                        "value": value,
                        "currency": "USD",
                        "return_basis": basis,
                        "source": "TEST",
                        "provenance": "LOCAL",
                    }
                )
        denied = analyze({"A": 0.5, "B": 0.5}, history=rows, reporting_currency="USD")
        allowed = analyze(
            {"A": 0.5, "B": 0.5},
            history=rows,
            reporting_currency="USD",
            price_only_opt_in_asset_ids=("B",),
        )
        self.assertEqual(denied.risk["reason_code"], "UNAVAILABLE_PRICE_ONLY")
        self.assertIn("MIXED_RETURN_BASIS", allowed.portfolio["history"]["quality_flags"])


class CliTests(unittest.TestCase):
    def invoke(self, *arguments: str) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli_main(list(arguments))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_help_human_json_and_exit_codes(self):
        code, human, error = self.invoke(
            "analyze",
            str(PORTFOLIO),
            "--history",
            str(HISTORY),
            "--reporting-currency",
            "USD",
        )
        self.assertEqual((code, error), (0, ""))
        self.assertIn("Annual volatility:", human)

        code, output, _ = self.invoke(
            "stress",
            str(PORTFOLIO),
            "--shocks",
            str(SHOCKS),
            "--reporting-currency",
            "USD",
            "--format",
            "json",
        )
        self.assertEqual(code, 0)
        json.dumps(json.loads(output), allow_nan=False)

        code, _, error = self.invoke("analyze", str(PORTFOLIO))
        self.assertEqual(code, 2)
        self.assertIn("reporting_currency is required", error)

    def test_cli_python_semantic_parity(self):
        expected = analyze(PORTFOLIO, history=HISTORY, reporting_currency="USD").to_dict()
        code, output, _ = self.invoke(
            "analyze",
            str(PORTFOLIO),
            "--history",
            str(HISTORY),
            "--reporting-currency",
            "USD",
            "--format",
            "json",
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), expected)

    def test_examples_are_listed_without_mutation(self):
        code, output, _ = self.invoke("examples", "--format", "json")
        payload = json.loads(output)
        self.assertEqual(code, 0)
        self.assertEqual([item["name"] for item in payload["files"]], [
            "portfolio.csv",
            "history.csv",
            "stress.json",
        ])


class ExamplesAndNotebookTests(unittest.TestCase):
    def test_example_scripts_use_public_api_and_run_offline(self):
        for path in sorted((ROOT / "examples").glob("*.py")):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("portfolio_fragility.", source)
            namespace = {"__name__": "__main__", "__file__": str(path)}
            with self.subTest(path=path), contextlib.redirect_stdout(io.StringIO()):
                exec(compile(source, str(path), "exec"), namespace)

    def test_two_notebooks_are_valid_and_code_cells_run(self):
        paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(
            [path.name for path in paths],
            ["getting-started.ipynb", "historical-stress.ipynb"],
        )
        for path in paths:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(notebook["nbformat"], 4)
            namespace: dict[str, object] = {}
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                self.assertNotIn("portfolio_fragility.", source)
                with self.subTest(path=path, source=source):
                    exec(compile(source, str(path), "exec"), namespace)


if __name__ == "__main__":
    unittest.main()
