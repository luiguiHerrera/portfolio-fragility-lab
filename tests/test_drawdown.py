import unittest

from portfolio_fragility.drawdown import drawdown_analysis, static_share_path


class DrawdownTests(unittest.TestCase):
    def test_static_share_path(self):
        result = static_share_path(
            ["A", "B"],
            [0.6, 0.4],
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            [[100, 100], [90, 100], [99, 105]],
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["quantities"], [0.006, 0.004])
        for actual, expected in zip(result["wealth"], [1.0, 0.94, 1.014], strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(result["peak_date"], "2024-01-01")
        self.assertEqual(result["trough_date"], "2024-01-02")
        self.assertEqual(result["recovery_date"], "2024-01-03")

    def test_tied_trough_uses_earliest_and_peak_plateau_uses_latest(self):
        result = drawdown_analysis(
            ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            [1.0, 1.1, 1.1, 0.9, 0.9],
        )
        self.assertEqual(result["peak_date"], "2024-01-03")
        self.assertEqual(result["trough_date"], "2024-01-04")
        self.assertEqual(result["recovery_status"], "NOT_RECOVERED_BY_AS_OF")
        self.assertIsNone(result["recovery_date"])
        self.assertEqual(result["duration_so_far_observations"], 1)

    def test_recovery_and_underwater_period(self):
        result = drawdown_analysis(
            [f"2024-01-0{day}" for day in range(1, 8)],
            [1, 1.1, 1.05, 0.88, 0.99, 1.1, 1.12],
        )
        self.assertEqual(result["recovery_status"], "RECOVERED")
        self.assertEqual(result["recovery_date"], "2024-01-06")
        self.assertEqual(result["underwater_periods"][0]["start_date"], "2024-01-03")
        self.assertEqual(result["underwater_periods"][0]["end_date"], "2024-01-06")
        self.assertEqual(result["underwater_periods"][0]["underwater_observations_from_start"], 3)


if __name__ == "__main__":
    unittest.main()
