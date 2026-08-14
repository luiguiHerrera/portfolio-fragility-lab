import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from portfolio_fragility import PortfolioInputError, analyze, stress
from portfolio_fragility.cli import main as cli_main
from portfolio_fragility.inputs import load_shocks


class StrictJsonDuplicateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, name: str, payload: str) -> Path:
        path = self.root / name
        path.write_text(payload, encoding="utf-8")
        return path

    def assert_duplicate_key(self, callback, duplicate_key: str) -> PortfolioInputError:
        with self.assertRaises(PortfolioInputError) as raised:
            callback()
        error = raised.exception
        self.assertEqual(error.reason_code, "DUPLICATE_KEY")
        self.assertEqual(error.observed["duplicate_key"], duplicate_key)
        self.assertIn(repr(duplicate_key), str(error))
        json.dumps(error.to_dict(), allow_nan=False, sort_keys=True)
        return error

    def test_duplicate_top_level_asset_key_rejects_same_and_different_values(self):
        for values in ((10, 10), (10, 90)):
            path = self.write(
                f"portfolio-{values[0]}-{values[1]}.json",
                f'{{"A":{values[0]},"A":{values[1]}}}',
            )
            with self.subTest(values=values):
                self.assert_duplicate_key(
                    lambda: analyze(path, reporting_currency="USD"),
                    "A",
                )

    def test_duplicate_nested_portfolio_field_is_rejected_recursively(self):
        path = self.write(
            "nested-portfolio.json",
            '{"reporting_currency":"USD","holdings":'
            '[{"asset":"A","weight":1,"weight":2}]}',
        )
        self.assert_duplicate_key(lambda: analyze(path), "weight")

    def test_duplicate_history_field_is_rejected(self):
        path = self.write(
            "history.json",
            '{"history":[{"asset":"A","asset":"A","date":"2024-01-02",'
            '"value":100,"currency":"USD","return_basis":"TOTAL_RETURN",'
            '"source":"TEST","provenance":"LOCAL"}]}',
        )
        self.assert_duplicate_key(
            lambda: analyze({"A": 1}, history=path, reporting_currency="USD"),
            "asset",
        )

    def test_duplicate_fx_field_is_rejected(self):
        history = [
            {
                "asset": "A",
                "date": day,
                "value": value,
                "currency": "EUR",
                "return_basis": "TOTAL_RETURN",
                "source": "TEST",
                "provenance": "LOCAL",
            }
            for day, value in (("2024-01-02", 100), ("2024-01-03", 101))
        ]
        path = self.write(
            "fx.json",
            '{"fx":[{"reporting_currency":"USD","local_currency":"EUR",'
            '"date":"2024-01-02","value":1.1,"value":1.2,"provenance":"LOCAL"}]}',
        )
        self.assert_duplicate_key(
            lambda: analyze(
                {"A": 1},
                history=history,
                fx=path,
                reporting_currency="USD",
            ),
            "value",
        )

    def test_duplicate_shock_identifier_rejects_same_and_different_values(self):
        portfolio = {"A": 1}
        for values in ((-0.1, -0.1), (-0.1, -0.9)):
            path = self.write(
                f"shocks-{abs(values[0])}-{abs(values[1])}.json",
                f'{{"A":{values[0]},"A":{values[1]}}}',
            )
            with self.subTest(values=values):
                self.assert_duplicate_key(
                    lambda: stress(portfolio, path, reporting_currency="USD"),
                    "A",
                )

    def test_duplicate_wrapper_key_is_rejected_recursively(self):
        path = self.write(
            "wrapper.json",
            '{"reporting_currency":"USD","holdings":[{"asset":"A","weight":1}],'
            '"holdings":[{"asset":"B","weight":1}]}',
        )
        self.assert_duplicate_key(lambda: analyze(path), "holdings")

    def test_duplicate_input_stops_before_portfolio_calculation(self):
        path = self.write("no-analysis.json", '{"A":10,"A":90}')
        with patch("portfolio_fragility.api.normalize_weights") as calculation:
            self.assert_duplicate_key(
                lambda: analyze(path, reporting_currency="USD"),
                "A",
            )
        calculation.assert_not_called()

    def test_cli_json_paths_return_explicit_machine_errors(self):
        portfolio = self.write("portfolio.json", '{"A":1,"A":2}')
        shocks = self.write("shocks.json", '{"A":-0.1,"A":-0.9}')
        valid_portfolio = self.write("valid-portfolio.json", '{"A":1}')
        cases = (
            ("analyze", str(portfolio), "--reporting-currency", "USD"),
            (
                "stress",
                str(valid_portfolio),
                "--shocks",
                str(shocks),
                "--reporting-currency",
                "USD",
            ),
        )
        for arguments in cases:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with self.subTest(arguments=arguments), contextlib.redirect_stdout(
                stdout
            ), contextlib.redirect_stderr(stderr):
                code = cli_main([*arguments, "--format", "json"])
            payload = json.loads(stdout.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(payload["status"], "UNAVAILABLE")
            section = "stress" if arguments[0] == "stress" else "portfolio"
            self.assertEqual(payload[section]["reason_code"], "DUPLICATE_KEY")


class ShockIdentifierCollisionTests(unittest.TestCase):
    def assert_collision(self, shocks) -> PortfolioInputError:
        with self.assertRaises(PortfolioInputError) as raised:
            stress({"A": 1}, shocks, reporting_currency="USD")
        error = raised.exception
        self.assertEqual(error.reason_code, "IDENTIFIER_COLLISION")
        self.assertEqual(error.observed["canonical_identifier"], "A")
        self.assertEqual(
            error.observed["normalization"],
            "STRIP_SURROUNDING_WHITESPACE",
        )
        self.assertEqual(len(error.observed["raw_identifiers"]), 2)
        self.assertNotEqual(*error.observed["raw_identifiers"])
        json.dumps(error.to_dict(), allow_nan=False, sort_keys=True)
        return error

    def test_python_mapping_collision_rejects_same_and_different_values(self):
        cases = (
            {"A": -0.1, " A ": -0.1},
            {"A": -0.1, " A ": -0.9},
            {" A": -0.1, "A ": -0.9},
            {"A": -0.1, "\tA\n": -0.9},
            {"A": -0.1, "A\u00a0": -0.9},
        )
        for shocks in cases:
            with self.subTest(shocks=shocks):
                error = self.assert_collision(shocks)
                for raw_identifier in shocks:
                    self.assertIn(repr(raw_identifier), str(error))

    def test_collision_stops_before_stress_calculation(self):
        with patch("portfolio_fragility.api.direct_stress") as calculation:
            self.assert_collision({"A": -0.1, " A ": -0.9})
        calculation.assert_not_called()

    def test_cli_collision_preserves_raw_identifiers_in_strict_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            portfolio = root / "portfolio.json"
            shocks = root / "shocks.json"
            portfolio.write_text('{"A":1}', encoding="utf-8")
            shocks.write_text('{"A":-0.1," A ":-0.9}', encoding="utf-8")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli_main(
                    [
                        "stress",
                        str(portfolio),
                        "--shocks",
                        str(shocks),
                        "--reporting-currency",
                        "USD",
                        "--format",
                        "json",
                    ]
                )
        self.assertEqual(code, 2)
        self.assertEqual(stderr.getvalue(), "")
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["stress"]["reason_code"], "IDENTIFIER_COLLISION")
        self.assertEqual(payload["stress"]["observed"]["raw_identifiers"], ["A", " A "])

    def test_only_surrounding_whitespace_is_normalized(self):
        distinct = load_shocks(
            {
                "A": -0.1,
                "a": -0.2,
                "A-B": -0.3,
                "A_B": -0.4,
                "é": -0.5,
                "e\u0301": -0.6,
            }
        )
        self.assertEqual(len(distinct), 6)
        self.assertEqual(distinct["A"], -0.1)
        self.assertEqual(distinct["a"], -0.2)

    def test_single_trimmed_identifier_round_trip_is_unambiguous(self):
        loaded = load_shocks({" A ": -0.25})
        self.assertEqual(loaded, {"A": -0.25})
        result = stress({"A": 1}, {" A ": -0.25}, reporting_currency="USD")
        self.assertEqual(result.status, "OK")
        self.assertEqual(result.stress["asset_ids"], ["A"])
        self.assertEqual(result.stress["resolved_direct_shocks"], [-0.25])


if __name__ == "__main__":
    unittest.main()
