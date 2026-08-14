import unittest

from portfolio_fragility.counterfactual import (
    change_holding,
    counterfactual_analysis,
    remove_holding,
)
from portfolio_fragility.stress import covariance_stress, direct_stress, multi_stress, resolve_shocks


class StressAndCounterfactualTests(unittest.TestCase):
    def test_bucket_shock_and_asset_override_do_not_stack(self):
        resolved = resolve_shocks(
            ["A", "B"],
            ["BROAD_EQ", "BROAD_EQ"],
            {"BROAD_EQ": -0.3},
            {"A": -0.5},
        )
        self.assertEqual(resolved["resolved_direct_shocks"], [-0.5, -0.3])
        self.assertEqual(resolved["shock_sources"], ["ASSET_OVERRIDE", "PRIMARY_BUCKET"])
        direct = direct_stress(["A", "B"], [0.6, 0.4], resolved["resolved_direct_shocks"])
        self.assertAlmostEqual(direct["portfolio_stress_return"], -0.42)
        self.assertAlmostEqual(sum(direct["asset_contributions"]), direct["portfolio_stress_return"])

    def test_volatility_and_correlation_stress_is_separate(self):
        covariance = covariance_stress(
            ["A", "B"],
            [0.5, 0.5],
            [0.2, 0.1],
            [[1, 0], [0, 1]],
            [2, 1.5],
            0.5,
        )
        self.assertEqual(covariance["stressed_asset_volatility"], [0.4, 0.15000000000000002])
        self.assertEqual(covariance["stressed_correlation"], [[1.0, 0.5], [0.5, 1.0]])
        direct = direct_stress(["A", "B"], [0.5, 0.5], [-0.2, 0])
        combined = multi_stress(direct_result=direct, covariance_result=covariance)
        self.assertEqual(combined["semantics"], "HYPOTHETICAL_STRESS")
        self.assertIn("direct", combined)
        self.assertIn("covariance", combined)
        self.assertNotIn("combined_loss", combined)
        invalid = covariance_stress(
            ["A", "B"], [0.5, 0.5], [0.2, 0.1], [[0.9, 0], [0, 1]], [1, 1], 0
        )
        self.assertEqual(invalid["reason_code"], "INVALID_INPUT")

    def test_remove_change_and_sole_holding(self):
        removed = remove_holding(["A", "B", "C"], [0.5, 0.3, 0.2], "B")
        self.assertEqual(removed["normalized_weights"], [0.7142857142857143, 0.0, 0.28571428571428575])
        changed = change_holding(["A", "B", "C"], [0.5, 0.3, 0.2], "A", 0.2)
        self.assertEqual(changed["normalized_weights"], [0.2, 0.48, 0.32000000000000006])
        sole = remove_holding(["ONLY"], [1.0], "ONLY")
        self.assertEqual(sole["reason_code"], "INVALID_COUNTERFACTUAL")

    def test_counterfactual_recomputes_supported_metrics_and_deltas(self):
        result = counterfactual_analysis(
            ["A", "B", "C"],
            [0.5, 0.3, 0.2],
            [[0.04, 0.006, 0], [0.006, 0.01, 0.002], [0, 0.002, 0.0225]],
            change_asset_id="A",
            target_normalized_weight=0.2,
        )
        self.assertEqual(result["status"], "OK")
        self.assertTrue(result["covariance_unchanged"])
        for metric in ("hhi", "effective_holdings", "portfolio_variance", "portfolio_volatility", "diversification_ratio"):
            self.assertAlmostEqual(
                result["deltas"][metric],
                result["counterfactual"][metric] - result["baseline"][metric],
            )


if __name__ == "__main__":
    unittest.main()
