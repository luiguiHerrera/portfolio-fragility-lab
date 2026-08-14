import unittest

from portfolio_fragility.risk import euler_errors, portfolio_risk
from portfolio_fragility.statistics import correlation_from_covariance, sample_covariance


def return_rows(count):
    return [
        [0.001 * ((index % 7) - 3), 0.0008 * (((index * 3) % 11) - 5)]
        for index in range(count)
    ]


class StatisticsAndRiskTests(unittest.TestCase):
    def test_sample_boundaries_59_60_251_252(self):
        ids = ["A", "B"]
        self.assertEqual(
            sample_covariance(ids, return_rows(59))["reason_code"],
            "INSUFFICIENT_OBSERVATIONS",
        )
        self.assertEqual(sample_covariance(ids, return_rows(60))["quality_flags"], ["LOW_SAMPLE"])
        self.assertEqual(sample_covariance(ids, return_rows(251))["quality_flags"], ["LOW_SAMPLE"])
        self.assertEqual(sample_covariance(ids, return_rows(252))["quality_flags"], [])
        self.assertEqual(sample_covariance(ids, return_rows(253))["observation_count"], 252)

    def test_two_pass_sample_covariance_and_annualization(self):
        returns = [[0.01, 0.02], [0.03, 0.01], [0.02, 0.04]]
        result = sample_covariance(
            ["A", "B"], returns, minimum_observations=2, maximum_observations=252
        )
        self.assertEqual(result["status"], "OK")
        self.assertAlmostEqual(result["covariance_daily"][0][0], 0.0001)
        self.assertAlmostEqual(result["covariance_daily"][0][1], -0.00005)
        self.assertAlmostEqual(result["covariance_annual"][0][0], 0.0252)
        self.assertEqual(result["covariance_daily"][0][1], result["covariance_daily"][1][0])

    def test_perfect_correlation_and_degenerate_asset(self):
        perfect = correlation_from_covariance(["A", "B"], [[0.04, 0.02], [0.02, 0.01]])
        for row in perfect["correlation"]:
            for value in row:
                self.assertAlmostEqual(value, 1.0)
        degenerate = correlation_from_covariance(["A", "B"], [[0.04, 0.0], [0.0, 0.0]])
        self.assertEqual(degenerate["reason_code"], "DEGENERATE_CORRELATION")
        self.assertEqual(degenerate["affected_asset_ids"], ["B"])

    def test_euler_decomposition_and_diversification(self):
        result = portfolio_risk(
            ["A", "B", "C"],
            [0.5, 0.25, 0.25],
            [[0.04, 0.006, 0], [0.006, 0.01, 0.002], [0, 0.002, 0.0225]],
        )
        self.assertEqual(result["status"], "OK")
        component_error, percentage_error = euler_errors(result)
        self.assertLessEqual(component_error, 1e-10)
        self.assertLessEqual(percentage_error, 1e-10)
        self.assertGreaterEqual(result["diversification_ratio"], 1 - 1e-10)

    def test_negative_risk_contributions_are_preserved(self):
        result = portfolio_risk(
            ["A", "B"], [0.8, 0.2], [[0.04, -0.015], [-0.015, 0.01]]
        )
        self.assertLess(result["marginal_contribution"][1], 0)
        self.assertLess(result["component_contribution"][1], 0)
        self.assertLess(result["percentage_contribution"][1], 0)
        self.assertLessEqual(max(euler_errors(result)), 1e-10)

    def test_zero_volatility_and_invalid_covariance(self):
        zero = portfolio_risk(["A", "B"], [0.5, 0.5], [[0, 0], [0, 0]])
        self.assertEqual(zero["reason_code"], "ZERO_PORTFOLIO_VOLATILITY")
        nonsymmetric = portfolio_risk(["A", "B"], [0.5, 0.5], [[1, 0.2], [0.1, 1]])
        self.assertEqual(nonsymmetric["reason_code"], "INVALID_INPUT")
        negative = portfolio_risk(["A", "B"], [0.5, 0.5], [[-1, 0], [0, 1]])
        self.assertEqual(negative["reason_code"], "INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
