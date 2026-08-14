import unittest

from portfolio_fragility.clustering import behaviour_clusters


class ClusteringTests(unittest.TestCase):
    def test_complete_linkage_requires_every_cross_pair_at_threshold(self):
        result = behaviour_clusters(
            ["A", "B", "C", "D"],
            [0.4, 0.3, 0.2, 0.1],
            [
                [1, 0.8, 0.75, 0.1],
                [0.8, 1, 0.70, 0.05],
                [0.75, 0.70, 1, 0.2],
                [0.1, 0.05, 0.2, 1],
            ],
            observation_count=252,
        )
        self.assertEqual(result["cluster_count"], 2)
        self.assertEqual(result["clusters"][0]["asset_ids"], ["A", "B", "C"])
        self.assertAlmostEqual(result["largest_cluster_capital_share"], 0.9)

    def test_below_threshold_blocks_complete_linkage_merge(self):
        result = behaviour_clusters(
            ["A", "B", "C"],
            [0.4, 0.35, 0.25],
            [[1, 0.9, 0.9], [0.9, 1, 0.699999], [0.9, 0.699999, 1]],
            observation_count=60,
        )
        self.assertEqual(result["clusters"][0]["asset_ids"], ["A", "B"])
        self.assertEqual(result["cluster_count"], 2)
        self.assertEqual(result["quality_flags"], ["LOW_SAMPLE"])

    def test_lexicographic_tie_break_is_stable(self):
        result = behaviour_clusters(
            ["A", "B", "C"],
            [1 / 3, 1 / 3, 1 / 3],
            [[1, 0.8, 0.8], [0.8, 1, 0.6], [0.8, 0.6, 1]],
            observation_count=252,
        )
        self.assertEqual(result["clusters"][0]["asset_ids"], ["A", "B"])
        self.assertEqual(result["clusters"][1]["asset_ids"], ["C"])

    def test_requires_three_holdings_and_sixty_returns(self):
        few = behaviour_clusters(["A", "B"], [0.5, 0.5], [[1, 0], [0, 1]], observation_count=252)
        self.assertEqual(few["reason_code"], "INSUFFICIENT_HOLDINGS")
        short = behaviour_clusters(
            ["A", "B", "C"],
            [0.4, 0.3, 0.3],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            observation_count=59,
        )
        self.assertEqual(short["reason_code"], "INSUFFICIENT_OBSERVATIONS")


if __name__ == "__main__":
    unittest.main()
