from datetime import date, timedelta
import unittest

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
from portfolio_fragility.statistics import (
    _SeriesBinding,
    _align_series_bindings,
    _canonicalize_asset_series,
    _canonicalize_proxy_consent,
    align_asset_series,
)


EPISODE_ID = "COVID_CRASH"
START = date(2020, 2, 19)
END = date(2020, 3, 23)


def observations() -> tuple[Observation, ...]:
    days = [START]
    while days[-1] + timedelta(days=7) < END:
        days.append(days[-1] + timedelta(days=7))
    days.append(END)
    return tuple(Observation(day, 100.0 + index) for index, day in enumerate(days))


def series(asset_id: str) -> AssetSeries:
    return AssetSeries(
        asset_id,
        "USD",
        ReturnBasis.TOTAL_RETURN,
        observations(),
        CoverageMetadata("CANONICAL_SOURCE", "CANONICAL_PROVENANCE", START, END),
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


def consent() -> ProxyConsent:
    return ProxyConsent(
        "A",
        EPISODE_ID,
        "B",
        "Proxy B",
        "CANONICAL_SOURCE",
        "Explicit canonical mapping.",
        (START, END),
        "The proxy is not the requested asset.",
        provenance="CANONICAL_PROVENANCE",
        return_basis=ReturnBasis.TOTAL_RETURN,
    )


class IdentitySwitchSeries(AssetSeries):
    def __getattribute__(self, name):
        if name == "asset_id":
            current = object.__getattribute__(self, "_identity_reads")
            object.__setattr__(self, "_identity_reads", current + 1)
            return "A" if current == 0 else "B"
        return super().__getattribute__(name)

    def arm(self):
        object.__setattr__(self, "_identity_reads", 0)
        return self


class ObservationSwitch(Observation):
    def __getattribute__(self, name):
        if name == "value":
            current = object.__getattribute__(self, "_value_reads")
            object.__setattr__(self, "_value_reads", current + 1)
            return 100.0 if current == 0 else 1000.0
        return super().__getattribute__(name)

    def arm(self):
        object.__setattr__(self, "_value_reads", 0)
        return self


class MetadataSwitchSeries(AssetSeries):
    def __getattribute__(self, name):
        if name == "coverage":
            current = object.__getattribute__(self, "_coverage_reads")
            object.__setattr__(self, "_coverage_reads", current + 1)
            source = "CANONICAL_SOURCE" if current == 0 else "ALTERED_SOURCE"
            return CoverageMetadata(source, "ALTERED_PROVENANCE", START, END)
        if name == "return_basis":
            current = object.__getattribute__(self, "_basis_reads")
            object.__setattr__(self, "_basis_reads", current + 1)
            return (
                ReturnBasis.TOTAL_RETURN
                if current == 0
                else ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED
            )
        return super().__getattribute__(name)

    def arm(self):
        object.__setattr__(self, "_coverage_reads", 0)
        object.__setattr__(self, "_basis_reads", 0)
        return self


class ContextSwitchConsent(ProxyConsent):
    def __getattribute__(self, name):
        if name == "episode_id":
            current = object.__getattribute__(self, "_episode_reads")
            object.__setattr__(self, "_episode_reads", current + 1)
            return EPISODE_ID if current == 0 else "DOTCOM_TECH_UNWIND"
        return super().__getattribute__(name)

    def arm(self):
        object.__setattr__(self, "_episode_reads", 0)
        return self


class IdentitySwitchHolding(PortfolioHolding):
    def __getattribute__(self, name):
        if name == "asset_id":
            current = object.__getattribute__(self, "_identity_reads")
            object.__setattr__(self, "_identity_reads", current + 1)
            return "A" if current == 0 else "B"
        return super().__getattribute__(name)

    def arm(self):
        object.__setattr__(self, "_identity_reads", 0)
        return self


class CanonicalizationBoundaryTests(unittest.TestCase):
    def test_exact_normal_series_remains_accepted(self):
        result = historical_replay(portfolio("A"), {"A": series("A")}, EPISODE_ID)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["asset_ids"], ["A"])
        self.assertEqual(result["provenance"]["assets"][0]["series_asset_id"], "A")

    def test_exact_proxy_remains_accepted_and_visible(self):
        result = historical_replay(
            portfolio("A"),
            {"B": series("B")},
            EPISODE_ID,
            proxy_consents=(consent(),),
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["quality_flags"], ["USES_PROXY"])
        self.assertEqual(result["provenance"]["assets"][0]["series_asset_id"], "B")
        self.assertEqual(result["proxy_metadata"][0]["proxy_asset_id"], "B")

    def test_stateful_series_identity_subtype_is_rejected(self):
        supplied = IdentitySwitchSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            observations(),
            CoverageMetadata("CANONICAL_SOURCE", "CANONICAL_PROVENANCE", START, END),
        ).arm()
        aligned = align_asset_series([supplied], "USD")
        result = historical_replay(portfolio("A"), {"A": supplied}, EPISODE_ID)
        self.assertEqual(aligned["reason_code"], "INVALID_INPUT")
        self.assertEqual(result["reason_code"], "INVALID_INPUT")
        self.assertNotIn("wealth", result)

    def test_stateful_observation_subtype_is_rejected(self):
        altered = ObservationSwitch(START, 100.0).arm()
        supplied = AssetSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            (altered,) + observations()[1:],
            CoverageMetadata("CANONICAL_SOURCE", "CANONICAL_PROVENANCE", START, END),
        )
        result = historical_replay(portfolio("A"), {"A": supplied}, EPISODE_ID)
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_stateful_provenance_and_basis_subtype_is_rejected(self):
        supplied = MetadataSwitchSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            observations(),
            CoverageMetadata("CANONICAL_SOURCE", "CANONICAL_PROVENANCE", START, END),
        ).arm()
        result = historical_replay(portfolio("A"), {"A": supplied}, EPISODE_ID)
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_stateful_proxy_context_subtype_is_rejected(self):
        supplied = ContextSwitchConsent(
            "A",
            EPISODE_ID,
            "B",
            "Proxy B",
            "CANONICAL_SOURCE",
            "Explicit canonical mapping.",
            (START, END),
            "The proxy is not the requested asset.",
            provenance="CANONICAL_PROVENANCE",
            return_basis=ReturnBasis.TOTAL_RETURN,
        ).arm()
        result = historical_replay(
            portfolio("A"),
            {"B": series("B")},
            EPISODE_ID,
            proxy_consents=(supplied,),
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_stateful_requested_holding_identity_subtype_is_rejected(self):
        altered_holding = IdentitySwitchHolding(
            "A", 1.0, "USD", ReturnBasis.TOTAL_RETURN
        ).arm()
        altered_portfolio = PortfolioInput((altered_holding,), "USD")
        result = historical_replay(
            altered_portfolio,
            {"A": series("A")},
            EPISODE_ID,
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_canonical_series_snapshot_survives_external_mutation(self):
        supplied = series("A")
        canonical, error = _canonicalize_asset_series(supplied)
        self.assertIsNone(error)
        self.assertIsNotNone(canonical)
        object.__setattr__(supplied, "asset_id", "B")
        object.__setattr__(supplied.observations[0], "value", 9999.0)
        object.__setattr__(supplied.coverage, "source", "ALTERED_SOURCE")
        object.__setattr__(
            supplied, "return_basis", ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED
        )
        result = _align_series_bindings([_SeriesBinding("A", canonical)], "USD")
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["asset_ids"], ["A"])
        self.assertEqual(result["values"][0], [100.0])
        self.assertEqual(result["provenance"]["assets"][0]["source"], "CANONICAL_SOURCE")
        self.assertEqual(result["return_basis"], "TOTAL_RETURN")

    def test_canonical_proxy_snapshot_survives_external_mutation(self):
        supplied_series = series("B")
        supplied_consent = consent()
        canonical_series, series_error = _canonicalize_asset_series(supplied_series)
        canonical_consent, consent_error = _canonicalize_proxy_consent(supplied_consent)
        self.assertIsNone(series_error)
        self.assertIsNone(consent_error)
        object.__setattr__(supplied_series, "asset_id", "C")
        object.__setattr__(supplied_series.coverage, "provenance", "ALTERED")
        object.__setattr__(supplied_consent, "proxy_asset_id", "C")
        object.__setattr__(supplied_consent, "episode_id", "DOTCOM_TECH_UNWIND")
        result = _align_series_bindings(
            [_SeriesBinding("A", canonical_series, canonical_consent)],
            "USD",
            episode_id=EPISODE_ID,
            affected_dates=(START, END),
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["provenance"]["assets"][0]["series_asset_id"], "B")
        self.assertEqual(result["proxy_metadata"][0]["proxy_asset_id"], "B")
        self.assertEqual(result["proxy_metadata"][0]["provenance"], "CANONICAL_PROVENANCE")

    def test_mutable_observation_container_is_rejected(self):
        supplied = AssetSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            list(observations()),
            CoverageMetadata("CANONICAL_SOURCE", "CANONICAL_PROVENANCE", START, END),
        )
        result = align_asset_series([supplied], "USD")
        self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_malformed_proxy_consent_containers_return_typed_unavailable(self):
        for malformed in (None, 7):
            with self.subTest(malformed=malformed):
                result = historical_replay(
                    portfolio("A"),
                    {"B": series("B")},
                    EPISODE_ID,
                    proxy_consents=malformed,
                )
                self.assertEqual(result["status"], "UNAVAILABLE")
                self.assertEqual(result["reason_code"], "INVALID_INPUT")

    def test_counterfactual_composition_rejects_behavior_bearing_series(self):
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
        altered = IdentitySwitchSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            observations(),
            CoverageMetadata("CANONICAL_SOURCE", "CANONICAL_PROVENANCE", START, END),
        ).arm()
        result = historical_replay(
            changed_portfolio,
            {"A": altered, "B": series("B")},
            EPISODE_ID,
        )
        self.assertEqual(result["reason_code"], "INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
