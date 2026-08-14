from datetime import date, timedelta
import json
import math
import unittest

from portfolio_fragility.clustering import behaviour_clusters
from portfolio_fragility.conformance import _compare, execute_fixture
from portfolio_fragility.concentration import concentration_metrics
from portfolio_fragility.counterfactual import (
    change_holding,
    counterfactual_analysis,
    remove_holding,
)
from portfolio_fragility.models import (
    AssetSeries,
    CoverageMetadata,
    FxSeries,
    Observation,
    PortfolioHolding,
    PortfolioInput,
    ProxyConsent,
    ReturnBasis,
)
from portfolio_fragility.replay import HISTORICAL_EPISODES, historical_replay
from portfolio_fragility.drawdown import drawdown_analysis
from portfolio_fragility.risk import portfolio_risk
from portfolio_fragility.statistics import (
    align_asset_series,
    correlation_from_covariance,
    sample_covariance,
    simple_returns,
)
from portfolio_fragility.stress import covariance_stress, direct_stress, resolve_shocks
from portfolio_fragility.validation import normalize_weights, result_is_strict_json


EPISODE_ID = "COVID_CRASH"
START = date(2020, 2, 19)
END = date(2020, 3, 23)


def observations(start=START, end=END, growth=0.001):
    days = [start]
    while days[-1] + timedelta(days=7) < end:
        days.append(days[-1] + timedelta(days=7))
    if days[-1] != end:
        days.append(end)
    return tuple(Observation(day, 100 * (1 + growth * index)) for index, day in enumerate(days))


def asset_series(
    asset_id,
    *,
    currency="USD",
    inception=START,
    start=START,
    end=END,
    growth=0.001,
):
    return AssetSeries(
        asset_id,
        currency,
        ReturnBasis.TOTAL_RETURN,
        observations(start, end, growth),
        CoverageMetadata("SYNTHETIC", "REVIEW_REGRESSION", inception, end),
    )


def portfolio(*asset_ids):
    weight = 1 / len(asset_ids)
    return PortfolioInput(
        tuple(
            PortfolioHolding(asset_id, weight, "USD", ReturnBasis.TOTAL_RETURN)
            for asset_id in asset_ids
        ),
        "USD",
    )


def proxy_consent(
    *,
    requested="A",
    proxy="B",
    episode=EPISODE_ID,
    name="Proxy B",
    source="SYNTHETIC",
    provenance="REVIEW_REGRESSION",
    basis=ReturnBasis.TOTAL_RETURN,
    rationale="Explicit test mapping",
    limitation="Not the requested asset.",
):
    return ProxyConsent(
        requested,
        episode,
        proxy,
        name,
        source,
        rationale,
        (START, END),
        limitation,
        provenance=provenance,
        return_basis=basis,
    )


class IdentityBindingRemediationTests(unittest.TestCase):
    def test_c01_requested_asset_and_internal_series_identity_must_match(self):
        result = historical_replay(portfolio("A"), {"A": asset_series("B")}, EPISODE_ID)
        self.assertEqual(result["status"], "UNAVAILABLE")
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertEqual(result["observed"]["series_asset_id"], "B")

    def test_c01_unlabeled_series_is_rejected(self):
        result = historical_replay(portfolio("A"), {"A": asset_series("")}, EPISODE_ID)
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_c01_proxy_cannot_be_used_without_consent(self):
        result = historical_replay(portfolio("A"), {"B": asset_series("B")}, EPISODE_ID)
        self.assertEqual(result["reason_code"], "MISSING_EPISODE_COVERAGE")
        self.assertNotIn("wealth", result)

    def test_c01_wrong_internal_proxy_identity_is_rejected(self):
        later = asset_series("A", inception=date(2025, 1, 1), start=date(2025, 1, 1), end=date(2025, 2, 1))
        result = historical_replay(
            portfolio("A"),
            {"A": later, "B": asset_series("WRONG")},
            EPISODE_ID,
            proxy_consents=(proxy_consent(),),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertEqual(result["observed"]["proxy_series_asset_id"], "WRONG")

    def test_c01_proxy_metadata_for_different_requested_asset_is_rejected(self):
        result = historical_replay(
            portfolio("A"),
            {"B": asset_series("B")},
            EPISODE_ID,
            proxy_consents=(proxy_consent(requested="C"),),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertEqual(result["affected_asset_ids"], ["C"])

    def test_c01_empty_proxy_metadata_is_rejected(self):
        result = historical_replay(
            portfolio("A"),
            {"B": asset_series("B")},
            EPISODE_ID,
            proxy_consents=(proxy_consent(name="", source="", rationale="", limitation=""),),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_c01_proxy_consent_is_episode_date_and_session_scoped(self):
        wrong_episode = proxy_consent(episode="DOTCOM_TECH_UNWIND")
        wrong_dates = ProxyConsent(
            "A",
            EPISODE_ID,
            "B",
            "Proxy B",
            "Synthetic",
            "Explicit test mapping",
            (START + timedelta(days=1), END),
            "Not the requested asset.",
            provenance="REVIEW_REGRESSION",
            return_basis=ReturnBasis.TOTAL_RETURN,
        )
        expired_session = ProxyConsent(
            "A",
            EPISODE_ID,
            "B",
            "Proxy B",
            "Synthetic",
            "Explicit test mapping",
            (START, END),
            "Not the requested asset.",
            session_only=False,
            provenance="REVIEW_REGRESSION",
            return_basis=ReturnBasis.TOTAL_RETURN,
        )
        for consent in (wrong_episode, wrong_dates, expired_session):
            with self.subTest(consent=consent):
                result = historical_replay(
                    portfolio("A"),
                    {"B": asset_series("B")},
                    EPISODE_ID,
                    proxy_consents=(consent,),
                )
                self.assertEqual(result["status"], "UNAVAILABLE")
                self.assertNotIn("wealth", result)

    def test_c01_correct_explicit_proxy_mapping_preserves_both_identities(self):
        result = historical_replay(
            portfolio("A"),
            {"B": asset_series("B")},
            EPISODE_ID,
            proxy_consents=(proxy_consent(),),
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["quality_flags"], ["USES_PROXY"])
        self.assertEqual(result["asset_ids"], ["A"])
        self.assertEqual(result["proxy_metadata"][0]["asset_id"], "A")
        self.assertEqual(result["proxy_metadata"][0]["proxy_asset_id"], "B")
        self.assertEqual(result["provenance"]["assets"][0]["asset_id"], "A")
        self.assertEqual(result["provenance"]["assets"][0]["series_asset_id"], "B")

    def test_c01_swapped_multi_asset_series_are_rejected(self):
        result = historical_replay(
            portfolio("A", "B"),
            {"A": asset_series("B"), "B": asset_series("A")},
            EPISODE_ID,
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_c01_mapping_order_cannot_change_correct_identity_resolution(self):
        first = historical_replay(
            portfolio("A", "B"),
            {"A": asset_series("A"), "B": asset_series("B", growth=-0.0002)},
            EPISODE_ID,
        )
        second = historical_replay(
            portfolio("A", "B"),
            {"B": asset_series("B", growth=-0.0002), "A": asset_series("A")},
            EPISODE_ID,
        )
        self.assertEqual(first, second)

    def test_c01_counterfactual_weights_cannot_bypass_replay_identity(self):
        changed = change_holding(["A", "B"], [0.5, 0.5], "A", 0.7)
        changed_portfolio = PortfolioInput(
            tuple(
                PortfolioHolding(asset_id, weight, "USD", ReturnBasis.TOTAL_RETURN)
                for asset_id, weight in zip(["A", "B"], changed["normalized_weights"], strict=True)
            ),
            "USD",
        )
        result = historical_replay(
            changed_portfolio,
            {"A": asset_series("B"), "B": asset_series("A")},
            EPISODE_ID,
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")


class InvariantRemediationTests(unittest.TestCase):
    def test_h01_correlation_rejects_nonfinite_nonsymmetric_and_out_of_range(self):
        cases = (
            [[1, math.nan], [math.nan, 1]],
            [[1, math.inf], [math.inf, 1]],
            [[1, 0.2], [0.1, 1]],
            [[1, 1.000000000002], [1.000000000002, 1]],
        )
        for covariance in cases:
            with self.subTest(covariance=covariance):
                result = correlation_from_covariance(["A", "B"], covariance)
                self.assertEqual(result["reason_code"], "INVALID_INPUT")
                self.assertTrue(result_is_strict_json(result))
                json.dumps(result, allow_nan=False)

    def test_h01_extreme_finite_arithmetic_never_leaks_nonfinite_json(self):
        normalized = normalize_weights([("A", 1e308), ("B", 1e308)])
        self.assertEqual(normalized["reason_code"], "INVALID_INPUT")
        self.assertTrue(result_is_strict_json(normalized))
        json.dumps(normalized, allow_nan=False)
        covariance = sample_covariance(
            ["A"], [[1e308], [-1e308]], minimum_observations=2
        )
        self.assertEqual(covariance["reason_code"], "INVALID_INPUT")
        self.assertTrue(result_is_strict_json(covariance))
        stressed = covariance_stress(["A"], [1.0], [1e308], [[1.0]], [2.0], 0.0)
        self.assertEqual(stressed["reason_code"], "INVALID_INPUT")
        self.assertTrue(result_is_strict_json(stressed))

    def test_h01_representative_public_results_are_strict_json(self):
        replay = historical_replay(
            portfolio("A"), {"A": asset_series("A")}, EPISODE_ID
        )
        results = (
            concentration_metrics(["A", "B"], [0.5, 0.5]),
            portfolio_risk(["A", "B"], [0.5, 0.5], [[0.04, 0.01], [0.01, 0.02]]),
            behaviour_clusters(
                ["A", "B", "C"],
                [0.4, 0.3, 0.3],
                [[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1]],
                observation_count=252,
            ),
            drawdown_analysis(
                ["2024-01-01", "2024-01-02", "2024-01-03"], [1, 0.8, 1]
            ),
            direct_stress(["A", "B"], [0.5, 0.5], [-0.2, 0]),
            change_holding(["A", "B"], [0.5, 0.5], "A", 0.2),
            replay,
        )
        for result in results:
            with self.subTest(result=result):
                self.assertTrue(result_is_strict_json(result))
                json.dumps(result, allow_nan=False)

    def test_h02_binary64_cluster_threshold_is_strict(self):
        below = math.nextafter(0.70, -math.inf)
        above = math.nextafter(0.70, math.inf)

        def cluster_count(correlation):
            return behaviour_clusters(
                ["A", "B", "C"],
                [0.4, 0.3, 0.3],
                [[1, correlation, 0], [correlation, 1, 0], [0, 0, 1]],
                observation_count=252,
            )["cluster_count"]

        self.assertEqual(cluster_count(below), 3)
        self.assertEqual(cluster_count(0.70), 2)
        self.assertEqual(cluster_count(above), 2)

    def test_h03_unavailable_conformance_uses_generic_episode_registry(self):
        actual = execute_fixture(
            {
                "fixture_id": "UNAVAILABLE_ASSET_NOT_EXIST_001",
                "inputs": {
                    "episode_id": "GFC_HOUSING_CREDIT",
                    "positive_weight_asset_ids": ["EXISTING", "LATER"],
                    "asset_inception_dates": {
                        "EXISTING": "2000-01-01",
                        "LATER": "2015-01-01",
                    },
                    "proxy_opt_in": False,
                },
            }
        )
        self.assertEqual(actual["reason_code"], "ASSET_NOT_EXIST")
        self.assertEqual(actual["required"]["coverage_start"], "2007-10-09")
        self.assertEqual(actual["required"]["coverage_end"], "2009-03-09")

    def test_h04_registry_has_four_episodes_and_nested_diagnostic(self):
        self.assertEqual(len(HISTORICAL_EPISODES), 4)
        diagnostic = HISTORICAL_EPISODES["INFLATION_RATES_2022"]["diagnostic_subwindow"]
        self.assertEqual(diagnostic["start"], "2022-01-03")
        self.assertEqual(diagnostic["end"], "2022-10-12")
        rejected = historical_replay(
            portfolio("A"), {"A": asset_series("A")}, "2022_EQUITY_DRAWDOWN_DIAGNOSTIC"
        )
        self.assertEqual(rejected["reason_code"], "INVALID_INPUT")

    def test_m01_tiny_positive_other_holding_remains_valid(self):
        weights = [0.9999999999995, 0.0000000000005]
        removed = remove_holding(["A", "B"], weights, "A")
        changed = change_holding(["A", "B"], weights, "A", 0.5)
        self.assertEqual(removed["status"], "OK")
        self.assertEqual(removed["normalized_weights"], [0, 1.0])
        self.assertEqual(changed["status"], "OK")
        self.assertAlmostEqual(changed["normalized_weights"][1], 0.5)

    def test_m02_counterfactual_exposes_unchanged_cluster_membership(self):
        clusters = [["A", "B"], ["C"]]
        result = counterfactual_analysis(
            ["A", "B", "C"],
            [0.5, 0.3, 0.2],
            [[0.04, 0.006, 0], [0.006, 0.01, 0.002], [0, 0.002, 0.0225]],
            change_asset_id="A",
            target_normalized_weight=0.2,
            cluster_membership=clusters,
        )
        self.assertEqual(result["status"], "OK")
        self.assertTrue(result["covariance_unchanged"])
        self.assertTrue(result["cluster_membership_unchanged"])
        self.assertEqual(result["cluster_membership"], clusters)

    def test_m03_malformed_dates_and_unhashable_ids_are_typed(self):
        malformed_date = simple_returns(["2024-01-01", "not-a-date"], [[1], [2]])
        self.assertEqual(malformed_date["reason_code"], "INVALID_INPUT")
        unhashable_id = normalize_weights([([], 1)])
        self.assertEqual(unhashable_id["reason_code"], "INVALID_INPUT")
        unhashable_negative_id = normalize_weights([([], -1)])
        self.assertEqual(unhashable_negative_id["reason_code"], "INVALID_INPUT")

    def test_m04_near_zero_variance_clamp_boundary(self):
        clamped = portfolio_risk(["A"], [1.0], [[-5e-16]])
        rejected = portfolio_risk(["A"], [1.0], [[math.nextafter(-1e-15, -math.inf)]])
        self.assertEqual(clamped["reason_code"], "ZERO_PORTFOLIO_VOLATILITY")
        self.assertEqual(rejected["reason_code"], "INVALID_INPUT")

    def test_m04_mixed_currency_replay_is_end_to_end(self):
        usd = asset_series("A")
        eur = asset_series("B", currency="EUR", growth=-0.0002)
        fx = FxSeries(
            "USD",
            "EUR",
            tuple(Observation(item.date, 1.1) for item in eur.observations),
            "REVIEW_REGRESSION",
        )
        mixed_portfolio = PortfolioInput(
            (
                PortfolioHolding("A", 0.5, "USD", ReturnBasis.TOTAL_RETURN),
                PortfolioHolding("B", 0.5, "EUR", ReturnBasis.TOTAL_RETURN),
            ),
            "USD",
        )
        result = historical_replay(
            mixed_portfolio, {"A": usd, "B": eur}, EPISODE_ID, fx_series=(fx,)
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["reporting_currency"], "USD")
        self.assertEqual(result["provenance"]["fx"][0]["currency_pair"], "USD_PER_EUR")

    def test_l01_booleans_are_not_numeric_inputs(self):
        self.assertEqual(
            resolve_shocks(["A"], ["OTHER"], {"OTHER": True})["reason_code"],
            "INVALID_INPUT",
        )
        self.assertEqual(direct_stress(["A"], [1.0], [True])["reason_code"], "INVALID_INPUT")
        self.assertEqual(change_holding(["A", "B"], [0.5, 0.5], "A", True)["reason_code"], "INVALID_COUNTERFACTUAL")
        self.assertEqual(
            covariance_stress(["A"], [1.0], [0.2], [[1.0]], [1.0], True)["reason_code"],
            "INVALID_INPUT",
        )

    def test_l02_exact_field_override_rejects_float_for_integer_count(self):
        failures = []
        _compare(
            4,
            4.0,
            (1e-10, 1e-9),
            "$.holding_count",
            failures,
            "TEST",
            {"$.expected.holding_count": "EXACT"},
        )
        self.assertEqual(len(failures), 1)
        tolerant_failures = []
        _compare(
            4,
            4.0,
            (1e-10, 1e-9),
            "$.holding_count",
            tolerant_failures,
            "TEST",
            {},
        )
        self.assertEqual(tolerant_failures, [])
        wildcard_failures = []
        _compare(
            2,
            2.0,
            (1e-10, 1e-9),
            "$.clusters[0].member_count",
            wildcard_failures,
            "TEST",
            {"$.expected.clusters[*].member_count": "EXACT"},
        )
        self.assertEqual(len(wildcard_failures), 1)
        custom_tolerance_failures = []
        _compare(
            1.0,
            1.05,
            None,
            "$.value",
            custom_tolerance_failures,
            "TEST",
            {"$.expected.value": {"absolute": 0.1, "relative": 0}},
        )
        self.assertEqual(custom_tolerance_failures, [])

    def test_l03_currency_requires_iso_4217_membership(self):
        self.assertEqual(align_asset_series([asset_series("A")], "ZZZ")["reason_code"], "INVALID_INPUT")
        invalid_native = asset_series("A", currency="ZZZ")
        self.assertEqual(align_asset_series([invalid_native], "USD")["reason_code"], "INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
