import math
import unittest

from portfolio_fragility.concentration import concentration_from_holdings, concentration_metrics
from portfolio_fragility.validation import neumaier_sum, normalize_weights


class WeightAndConcentrationTests(unittest.TestCase):
    def test_normalizes_orders_and_excludes_zero_weight(self):
        result = normalize_weights([("C", 1), ("ZERO", 0), ("A", 2), ("B", 1)])
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["asset_ids"], ["A", "B", "C"])
        self.assertEqual(result["normalized_weights"], [0.5, 0.25, 0.25])
        self.assertTrue(result["normalization_applied"])

    def test_equal_one_holding_and_concentrated_portfolios(self):
        single = concentration_from_holdings([("ONLY", 7)])
        self.assertEqual(single["hhi"], 1.0)
        self.assertEqual(single["effective_holdings"], 1.0)
        equal = concentration_from_holdings([("B", 1), ("A", 1), ("C", 1)])
        self.assertAlmostEqual(equal["hhi"], 1 / 3)
        self.assertAlmostEqual(equal["effective_holdings"], 3)
        concentrated = concentration_metrics(
            ["A", "B", "C"], [0.98, 0.01, 0.01], top_n=[1, 2, 3]
        )
        self.assertEqual(concentrated["top_n_concentration"]["1"], 0.98)
        self.assertAlmostEqual(concentrated["top_n_concentration"]["3"], 1.0)

    def test_rejects_zero_invalid_short_and_duplicate_inputs(self):
        self.assertEqual(normalize_weights([("A", 0)])["reason_code"], "INVALID_INPUT")
        self.assertEqual(
            normalize_weights([("A", -0.1), ("B", 1.1)])["reason_code"],
            "UNSUPPORTED_PORTFOLIO",
        )
        self.assertEqual(normalize_weights([("A", math.nan)])["reason_code"], "INVALID_INPUT")
        self.assertEqual(normalize_weights([("A", True)])["reason_code"], "INVALID_INPUT")
        self.assertEqual(
            normalize_weights([("A", 1), ("A", 1)])["reason_code"], "INVALID_INPUT"
        )

    def test_compensated_sum_handles_adversarial_scale(self):
        self.assertEqual(neumaier_sum([1e16, 1.0, -1e16]), 1.0)
        result = normalize_weights([("A", 1e16), ("B", 1.0), ("C", 1.0)])
        self.assertEqual(result["status"], "OK")
        self.assertLessEqual(abs(neumaier_sum(result["normalized_weights"]) - 1), 1e-12)


if __name__ == "__main__":
    unittest.main()
