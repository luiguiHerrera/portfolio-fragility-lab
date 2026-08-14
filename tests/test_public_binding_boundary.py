from dataclasses import asdict
from datetime import date, timedelta
import unittest

import portfolio_fragility
import portfolio_fragility.models as models
import portfolio_fragility.statistics as statistics
from portfolio_fragility.counterfactual import counterfactual_analysis
from portfolio_fragility.models import (
    AssetSeries,
    CoverageMetadata,
    Observation,
    PortfolioHolding,
    PortfolioInput,
    ProxyConsent,
    ReturnBasis,
)
from portfolio_fragility.replay import historical_replay
from portfolio_fragility.statistics import align_asset_series


EPISODE_ID = "COVID_CRASH"
START = date(2020, 2, 19)
END = date(2020, 3, 23)


def series(
    asset_id: str,
    *,
    source: str = "BOUNDARY_SOURCE",
    provenance: str = "BOUNDARY_PROVENANCE",
    basis: ReturnBasis = ReturnBasis.TOTAL_RETURN,
) -> AssetSeries:
    days = [START]
    while days[-1] + timedelta(days=7) < END:
        days.append(days[-1] + timedelta(days=7))
    days.append(END)
    return AssetSeries(
        asset_id,
        "USD",
        basis,
        tuple(Observation(day, 100.0 + index) for index, day in enumerate(days)),
        CoverageMetadata(source, provenance, START, END),
    )


def portfolio(*asset_ids: str) -> PortfolioInput:
    return PortfolioInput(
        tuple(
            PortfolioHolding(
                asset_id,
                1.0 / len(asset_ids),
                "USD",
                ReturnBasis.TOTAL_RETURN,
            )
            for asset_id in asset_ids
        ),
        "USD",
    )


def consent(
    *,
    requested_asset_id: str = "A",
    proxy_asset_id: str = "B",
    episode_id: str = EPISODE_ID,
    source: str = "BOUNDARY_SOURCE",
    provenance: str = "BOUNDARY_PROVENANCE",
    basis: ReturnBasis = ReturnBasis.TOTAL_RETURN,
    rationale: str = "Explicit identity-bound test mapping.",
    limitation: str = "The proxy is not the requested asset.",
) -> ProxyConsent:
    return ProxyConsent(
        requested_asset_id,
        episode_id,
        proxy_asset_id,
        "Proxy B",
        source,
        rationale,
        (START, END),
        limitation,
        provenance=provenance,
        return_basis=basis,
    )


class PublicBindingBoundaryTests(unittest.TestCase):
    def test_unnecessary_public_relabeling_surface_is_removed(self):
        self.assertNotIn("SeriesBinding", portfolio_fragility.__all__)
        self.assertFalse(hasattr(portfolio_fragility, "SeriesBinding"))
        self.assertFalse(hasattr(models, "SeriesBinding"))
        self.assertFalse(hasattr(statistics, "align_series_bindings"))

    def test_public_direct_alignment_accepts_only_same_identity_series(self):
        result = align_asset_series([series("A")], "USD")
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["asset_ids"], ["A"])
        self.assertEqual(result["provenance"]["assets"][0]["series_asset_id"], "A")
        self.assertEqual(result["proxy_metadata"], [])
        self.assertNotIn("USES_PROXY", result["quality_flags"])

    def test_public_alignment_rejects_forged_binding_objects(self):
        class ForgedBinding:
            requested_asset_id = "A"
            asset_id = "A"
            series = series("B")
            proxy_asset_id = "B"

        result = align_asset_series([ForgedBinding()], "USD")
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertNotIn("values", result)

    def test_public_alignment_rejects_duplicate_identity(self):
        result = align_asset_series([series("A"), series("A")], "USD")
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_public_alignment_reorder_is_identity_invariant(self):
        first = align_asset_series([series("A"), series("B")], "USD")
        second = align_asset_series([series("B"), series("A")], "USD")
        self.assertEqual(first, second)

    def test_replay_rejects_missing_swapped_and_duplicate_internal_identities(self):
        missing = historical_replay(portfolio("A"), {}, EPISODE_ID)
        swapped = historical_replay(
            portfolio("A", "B"),
            {"A": series("B"), "B": series("A")},
            EPISODE_ID,
        )
        duplicate = historical_replay(
            portfolio("A", "B"),
            {"A": series("A"), "B": series("A")},
            EPISODE_ID,
        )
        self.assertEqual(missing["reason_code"], "MISSING_EPISODE_COVERAGE")
        self.assertEqual(swapped["reason_code"], "INVALID_INPUT")
        self.assertEqual(duplicate["reason_code"], "INVALID_INPUT")

    def test_mismatched_direct_series_cannot_trigger_an_authorized_proxy(self):
        wrong_direct = AssetSeries(
            "WRONG",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            series("B").observations,
            CoverageMetadata(
                "BOUNDARY_SOURCE",
                "BOUNDARY_PROVENANCE",
                date(2025, 1, 1),
                date(2025, 2, 1),
            ),
        )
        result = historical_replay(
            portfolio("A"),
            {"A": wrong_direct, "B": series("B")},
            EPISODE_ID,
            proxy_consents=(consent(),),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertEqual(result["observed"]["series_asset_id"], "WRONG")

    def test_proxy_and_direct_holding_cannot_share_one_series_identity(self):
        result = historical_replay(
            portfolio("A", "B"),
            {"B": series("B")},
            EPISODE_ID,
            proxy_consents=(consent(),),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertTrue(result["observed"]["duplicate_series_asset_ids"])

    def test_extra_or_reordered_supplied_series_cannot_change_replay(self):
        baseline = historical_replay(portfolio("A"), {"A": series("A")}, EPISODE_ID)
        extra_first = historical_replay(
            portfolio("A"),
            {"EXTRA": series("EXTRA"), "A": series("A")},
            EPISODE_ID,
        )
        extra_last = historical_replay(
            portfolio("A"),
            {"A": series("A"), "EXTRA": series("EXTRA")},
            EPISODE_ID,
        )
        self.assertEqual(baseline, extra_first)
        self.assertEqual(extra_first, extra_last)

    def test_proxy_without_exact_consent_context_is_rejected(self):
        cases = (
            (),
            (consent(requested_asset_id="C"),),
            (consent(proxy_asset_id="C"),),
            (consent(episode_id="DOTCOM_TECH_UNWIND"),),
        )
        for proxy_consents in cases:
            with self.subTest(proxy_consents=proxy_consents):
                result = historical_replay(
                    portfolio("A"),
                    {"B": series("B")},
                    EPISODE_ID,
                    proxy_consents=proxy_consents,
                )
                self.assertEqual(result["status"], "UNAVAILABLE")
                self.assertNotIn("wealth", result)

    def test_proxy_source_provenance_and_basis_must_match_series(self):
        cases = (
            consent(source="DIFFERENT_SOURCE"),
            consent(provenance="DIFFERENT_PROVENANCE"),
            consent(basis=ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED),
        )
        for proxy_consent in cases:
            with self.subTest(proxy_consent=proxy_consent):
                result = historical_replay(
                    portfolio("A"),
                    {"B": series("B")},
                    EPISODE_ID,
                    proxy_consents=(proxy_consent,),
                )
                self.assertEqual(result["reason_code"], "INVALID_INPUT")
                self.assertNotIn("wealth", result)

    def test_partial_proxy_metadata_is_rejected(self):
        incomplete = ProxyConsent(
            "A",
            EPISODE_ID,
            "B",
            "Proxy B",
            "BOUNDARY_SOURCE",
            "Explicit identity-bound test mapping.",
            (START, END),
            "The proxy is not the requested asset.",
        )
        result = historical_replay(
            portfolio("A"),
            {"B": series("B")},
            EPISODE_ID,
            proxy_consents=(incomplete,),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_malformed_consent_object_and_string_basis_are_rejected(self):
        class ForgedConsent:
            episode_id = EPISODE_ID
            affected_dates = (START, END)
            asset_id = "A"

        string_basis_payload = asdict(consent())
        string_basis_payload["return_basis"] = "TOTAL_RETURN"
        cases = (ForgedConsent(), ProxyConsent(**string_basis_payload))
        for proxy_consent in cases:
            with self.subTest(proxy_consent=proxy_consent):
                result = historical_replay(
                    portfolio("A"),
                    {"B": series("B")},
                    EPISODE_ID,
                    proxy_consents=(proxy_consent,),
                )
                self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_partial_series_metadata_is_rejected_at_public_boundary(self):
        malformed = AssetSeries(
            "B",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            series("B").observations,
            None,
        )
        result = historical_replay(
            portfolio("A"),
            {"B": malformed},
            EPISODE_ID,
            proxy_consents=(consent(),),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_exact_proxy_binding_is_accepted_and_visible(self):
        result = historical_replay(
            portfolio("A"),
            {"B": series("B")},
            EPISODE_ID,
            proxy_consents=(consent(),),
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["quality_flags"], ["USES_PROXY"])
        self.assertEqual(result["asset_ids"], ["A"])
        self.assertEqual(result["provenance"]["assets"][0]["series_asset_id"], "B")
        self.assertEqual(result["proxy_metadata"][0]["asset_id"], "A")
        self.assertEqual(result["proxy_metadata"][0]["proxy_asset_id"], "B")
        self.assertEqual(result["proxy_metadata"][0]["source"], "BOUNDARY_SOURCE")
        self.assertEqual(
            result["proxy_metadata"][0]["provenance"], "BOUNDARY_PROVENANCE"
        )
        self.assertEqual(result["proxy_metadata"][0]["return_basis"], "TOTAL_RETURN")

    def test_serialized_consent_tampering_cannot_create_trusted_binding(self):
        payload = asdict(consent())
        payload["provenance"] = "FORGED_PROVENANCE"
        forged = ProxyConsent(**payload)
        result = historical_replay(
            portfolio("A"),
            {"B": series("B")},
            EPISODE_ID,
            proxy_consents=(forged,),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_counterfactual_composition_cannot_bypass_replay_identity(self):
        changed = counterfactual_analysis(
            ["A", "B"],
            [0.5, 0.5],
            [[0.04, 0.01], [0.01, 0.03]],
            change_asset_id="A",
            target_normalized_weight=0.7,
        )
        changed_portfolio = PortfolioInput(
            tuple(
                PortfolioHolding(asset_id, weight, "USD", ReturnBasis.TOTAL_RETURN)
                for asset_id, weight in zip(
                    ["A", "B"], changed["counterfactual_weights"], strict=True
                )
            ),
            "USD",
        )
        replay = historical_replay(
            changed_portfolio,
            {"A": series("B"), "B": series("A")},
            EPISODE_ID,
        )
        self.assertEqual(replay["reason_code"], "INVALID_INPUT")

    def test_counterfactual_cluster_invariant_is_true_without_membership_payload(self):
        result = counterfactual_analysis(
            ["A", "B"],
            [0.5, 0.5],
            [[0.04, 0.01], [0.01, 0.03]],
            change_asset_id="A",
            target_normalized_weight=0.7,
        )
        self.assertEqual(result["status"], "OK")
        self.assertTrue(result["covariance_unchanged"])
        self.assertTrue(result["cluster_membership_unchanged"])
        self.assertIsNone(result["cluster_membership"])


if __name__ == "__main__":
    unittest.main()
