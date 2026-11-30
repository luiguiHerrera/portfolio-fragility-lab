"""Cross-language, manually derived vectors for the observed-metrics candidate."""

import json
import math
from datetime import date, timedelta
from pathlib import Path
import unittest

from portfolio_fragility.observed_metrics import (
    OBSERVED_METRICS_VERSION, daily_session_issue, observed_correlations,
    observed_covariance_stress, observed_drawdown, observed_history, observed_risk,
)

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures/contracts/pfl-observed-metrics-0.1.0-rc.1.json").read_text())


class ObservedMetricsTest(unittest.TestCase):
    def assert_close(self, actual, expected):
        absolute = 0 if expected and abs(expected) < 1e-50 else 1e-10
        self.assertTrue(math.isclose(actual, expected, abs_tol=absolute, rel_tol=1e-9), (actual, expected))

    def test_common_contract_identity(self):
        self.assertEqual(FIXTURE["contract"], OBSERVED_METRICS_VERSION)

    def test_common_risk_vectors(self):
        for vector in FIXTURE["riskVectors"]:
            with self.subTest(case=vector["id"]):
                ids, weights, covariance = (vector[key] for key in ("ids", "weights", "covariance"))
                correlations = observed_correlations(ids, covariance)
                self.assertEqual(correlations["status"], "OK")
                for row, expected in zip(correlations["matrix"], vector["correlation"], strict=True):
                    for cell, target in zip(row, expected, strict=True):
                        if target is None:
                            self.assertIsNone(cell)
                        else:
                            self.assert_close(cell, target)

                risk = observed_risk(ids, weights, covariance)
                self.assert_close(risk["volatility"]["value"], vector["volatility"])
                if vector["percentage"] is None:
                    for name in ("percentage", "diversification", "marginal", "component"):
                        self.assertEqual(risk[name]["reason_code"], "ZERO_PORTFOLIO_VOLATILITY")
                else:
                    for actual, expected in zip(risk["percentage"]["value"], vector["percentage"], strict=True):
                        self.assert_close(actual, expected)
                    self.assert_close(risk["diversification"]["value"], vector["diversification"])

                if "stress" not in vector:
                    continue
                scenario = vector["stress"]
                stressed = observed_covariance_stress(ids, weights, covariance, scenario["multipliers"], scenario["convergence"])
                self.assert_close(stressed["stressed_portfolio_volatility"], scenario["volatility"])
                for i, row in enumerate(stressed["stressed_covariance"]):
                    for j, cell in enumerate(row):
                        self.assert_close(cell, scenario["covariance"][i][j])
                        self.assertEqual(cell, stressed["stressed_covariance"][j][i])
                        if row[i] == 0:
                            self.assertIsNone(stressed["stressed_correlation"][i][j])
                ratio = stressed["metrics"]["diversification"]
                if scenario["diversification"] is None:
                    self.assertEqual(ratio["status"], "UNAVAILABLE")
                else:
                    self.assert_close(ratio["value"], scenario["diversification"])

    def test_common_drawdown_vectors(self):
        for vector in FIXTURE["drawdownVectors"]:
            with self.subTest(case=vector["id"]):
                result = observed_drawdown(FIXTURE["drawdownDates"], vector["wealth"])
                self.assert_close(result["maximum_drawdown"], vector["depth"])
                self.assertEqual(result["recovery_status"], vector["state"])
                self.assertEqual([result[x] for x in ("peak_date", "trough_date", "recovery_date")], vector["dates"])
                self.assertEqual([result[x]["calendar_days"] if result[x] else None
                                  for x in ("time_to_trough", "recovery_time", "total_underwater")], vector["days"])

    def test_common_calendar_vectors(self):
        for vector in FIXTURE["calendarVectors"]:
            with self.subTest(case=vector["id"]):
                self.assertEqual(daily_session_issue(vector["dates"], vector["declarations"]), vector["issue"])

    def test_reject_invalid_matrices(self):
        for matrix in (
            [[1, -.7, -.7], [-.7, 1, -.7], [-.7, -.7, 1]],
            [[0, 1, 0], [1, 1, 0], [0, 0, 1]],
            [[1, math.inf, 0], [math.inf, 1, 0], [0, 0, 1]],
        ):
            self.assertEqual(observed_correlations(["A", "B", "C"], matrix)["status"], "UNAVAILABLE")

    def test_daily_cash_portfolio_and_independent_short_path(self):
        dates = []
        for offset in range(150):
            day = date(2024, 1, 1) + timedelta(days=offset)
            if day.weekday() < 5:
                dates.append(day.isoformat())
            if len(dates) == 101:
                break
        rate = .239317 * math.sqrt(99 / (100 * 252))
        values = [[100, 100]]
        for i in range(1, 101):
            values.append([values[-1][0] * (1 + (rate if i % 2 else -rate)), 100])
        declarations = [{"frequency": "DAILY", "calendar": "WEEKDAYS"}] * 2
        result = observed_history(["ASSET", "CASH"], [.6, .4], dates, values, declarations)
        self.assertEqual(result["covariance"]["observation_count"], 100)
        self.assertEqual(result["pairs"]["matrix"], [[1, None], [None, None]])
        self.assertEqual(result["groups"]["reason_code"], "DEGENERATE_CORRELATION")
        self.assert_close(result["metrics"]["volatility"]["value"], .1435902)
        self.assertEqual(result["recovery"]["status"], "OK")
        short = observed_history(["ASSET", "CASH"], [.6, .4], dates[:5], values[:5], declarations)
        self.assertEqual(short["covariance"]["reason_code"], "INSUFFICIENT_OBSERVATIONS")
        self.assertEqual(short["recovery"]["status"], "OK")
        irregular = observed_history(["ASSET", "CASH"], [.6, .4], dates, values,
                                     [{"frequency": "DAILY", "calendar": "WEEKDAYS"},
                                      {"frequency": "WEEKLY", "calendar": "WEEKDAYS"}])
        self.assertEqual(irregular["covariance"]["observed"]["frequency_issue"], "UNQUALIFIED_CALENDAR")
        self.assertEqual(irregular["recovery"]["status"], "OK")
