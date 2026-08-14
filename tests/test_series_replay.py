from datetime import date, timedelta
import unittest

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
from portfolio_fragility.statistics import align_asset_series, simple_returns


def observations(start, end, growth=0.001):
    days = [start]
    while days[-1] + timedelta(days=7) < end:
        days.append(days[-1] + timedelta(days=7))
    if days[-1] != end:
        days.append(end)
    return tuple(Observation(day, 100 * (1 + growth * index)) for index, day in enumerate(days))


def series(
    asset_id,
    start,
    end,
    *,
    currency="USD",
    basis=ReturnBasis.TOTAL_RETURN,
    inception=None,
    growth=0.001,
):
    return AssetSeries(
        asset_id,
        currency,
        basis,
        observations(start, end, growth=growth),
        CoverageMetadata("SYNTHETIC", "TEST_ONLY", inception or start, end),
    )


class SeriesAndReplayTests(unittest.TestCase):
    def test_complete_case_alignment_has_no_fill_or_pairwise_deletion(self):
        a = AssetSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            (Observation(date(2024, 1, 1), 100), Observation(date(2024, 1, 2), 101), Observation(date(2024, 1, 3), 102)),
            CoverageMetadata("S", "P"),
        )
        b = AssetSeries(
            "B",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            (Observation(date(2024, 1, 1), 50), Observation(date(2024, 1, 3), 51)),
            CoverageMetadata("S", "P"),
        )
        result = align_asset_series([b, a], "USD")
        self.assertEqual(result["asset_ids"], ["A", "B"])
        self.assertEqual(result["dates"], ["2024-01-01", "2024-01-03"])
        self.assertEqual(len(result["values"]), 2)

    def test_gap_is_excluded_from_trailing_returns(self):
        result = simple_returns(
            ["2024-01-01", "2024-01-02", "2024-01-12"],
            [[100], [101], [102]],
        )
        self.assertEqual(result["dates"], ["2024-01-02"])
        self.assertEqual(result["excluded_gap_end_dates"], ["2024-01-12"])
        self.assertEqual(result["quality_flags"], ["GAPPED_SERIES"])

    def test_price_only_consent_mixed_basis_and_fx_missing(self):
        start, end = date(2024, 1, 1), date(2024, 1, 3)
        total = series("A", start, end)
        price = series("B", start, end, basis=ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED)
        denied = align_asset_series([total, price], "USD")
        self.assertEqual(denied["reason_code"], "UNAVAILABLE_PRICE_ONLY")
        allowed = align_asset_series([total, price], "USD", price_only_opt_in_asset_ids=["B"])
        self.assertEqual(allowed["quality_flags"], ["PRICE_RETURN_ONLY", "MIXED_RETURN_BASIS"])
        self.assertIn("distributions are omitted", allowed["limitations"][0])
        self.assertIn("not total return", allowed["limitations"][1])
        foreign = series("EUR_ASSET", start, end, currency="EUR")
        self.assertEqual(align_asset_series([foreign], "USD")["reason_code"], "FX_UNAVAILABLE")
        fx = FxSeries("USD", "EUR", observations(start, end, growth=0.0), "TEST")
        self.assertEqual(align_asset_series([foreign], "USD", fx_series=[fx])["status"], "OK")
        incomplete_fx = FxSeries(
            "USD",
            "EUR",
            (Observation(start, 1.1),),
            "TEST",
        )
        self.assertEqual(
            align_asset_series([foreign], "USD", fx_series=[incomplete_fx])["reason_code"],
            "FX_UNAVAILABLE",
        )
        self.assertEqual(align_asset_series([total], "usd")["reason_code"], "INVALID_INPUT")

    def test_all_frozen_historical_registry_windows_replay(self):
        for episode_id in (
            "DOTCOM_TECH_UNWIND",
            "GFC_HOUSING_CREDIT",
            "COVID_CRASH",
            "INFLATION_RATES_2022",
        ):
            window = HISTORICAL_EPISODES[episode_id]
            start, end = date.fromisoformat(window["start"]), date.fromisoformat(window["end"])
            portfolio = PortfolioInput(
                (
                    PortfolioHolding("A", 0.6, "USD", ReturnBasis.TOTAL_RETURN),
                    PortfolioHolding("B", 0.4, "USD", ReturnBasis.TOTAL_RETURN),
                ),
                "USD",
            )
            result = historical_replay(
                portfolio,
                {"A": series("A", start, end), "B": series("B", start, end, growth=-0.0002)},
                episode_id,
            )
            self.assertEqual(result["status"], "OK", episode_id)
            self.assertEqual(result["requested_window"], {"start": window["start"], "end": window["end"]})
            self.assertEqual(result["aligned_window"], result["requested_window"])
            self.assertEqual(result["semantics"], "HISTORICAL_REPLAY")
            self.assertEqual(result["units"]["wealth"], "per_initial_portfolio_unit")
            self.assertEqual(result["provenance"]["assets"][0]["source"], "SYNTHETIC")
        self.assertEqual(len(HISTORICAL_EPISODES), 4)
        self.assertEqual(
            HISTORICAL_EPISODES["INFLATION_RATES_2022"]["diagnostic_subwindow"]["end"],
            "2022-10-12",
        )

    def test_replay_rejects_gap_incomplete_history_and_mixed_basis(self):
        episode_id = "COVID_CRASH"
        start, end = date(2020, 2, 19), date(2020, 3, 23)
        portfolio = PortfolioInput(
            (PortfolioHolding("A", 1, "USD", ReturnBasis.TOTAL_RETURN),), "USD"
        )
        gapped = AssetSeries(
            "A",
            "USD",
            ReturnBasis.TOTAL_RETURN,
            (Observation(start, 100), Observation(start + timedelta(days=8), 90), Observation(end, 80)),
            CoverageMetadata("S", "P", start, end),
        )
        self.assertEqual(historical_replay(portfolio, {"A": gapped}, episode_id)["reason_code"], "GAPPED_SERIES")
        incomplete = series("A", start + timedelta(days=6), end, inception=start)
        self.assertEqual(
            historical_replay(portfolio, {"A": incomplete}, episode_id)["reason_code"],
            "MISSING_EPISODE_COVERAGE",
        )
        two_asset_portfolio = PortfolioInput(
            (
                PortfolioHolding("A", 0.5, "USD", ReturnBasis.TOTAL_RETURN),
                PortfolioHolding("B", 0.5, "USD", ReturnBasis.TOTAL_RETURN),
            ),
            "USD",
        )
        unavailable_aggregate = historical_replay(
            two_asset_portfolio,
            {"A": series("A", start, end), "B": series("B", start + timedelta(days=7), end, inception=start)},
            episode_id,
        )
        self.assertEqual(unavailable_aggregate["reason_code"], "MISSING_EPISODE_COVERAGE")
        self.assertNotIn("wealth", unavailable_aggregate)
        mismatched = series("A", start, end, basis=ReturnBasis.PRICE_RETURN_SPLIT_ADJUSTED)
        self.assertEqual(
            historical_replay(portfolio, {"A": mismatched}, episode_id)["reason_code"],
            "INVALID_INPUT",
        )
        foreign_portfolio = PortfolioInput(
            (PortfolioHolding("EUR_ASSET", 1, "EUR", ReturnBasis.TOTAL_RETURN),), "USD"
        )
        self.assertEqual(
            historical_replay(
                foreign_portfolio,
                {"EUR_ASSET": series("EUR_ASSET", start, end, currency="EUR")},
                episode_id,
            )["reason_code"],
            "FX_UNAVAILABLE",
        )

    def test_proxy_is_denied_by_default_and_explicit_when_allowed(self):
        episode_id = "DOTCOM_TECH_UNWIND"
        start, end = date(2000, 3, 10), date(2002, 10, 9)
        portfolio = PortfolioInput(
            (PortfolioHolding("LATER", 1, "USD", ReturnBasis.TOTAL_RETURN),), "USD"
        )
        later = series("LATER", date(2015, 1, 1), date(2015, 2, 1))
        denied = historical_replay(portfolio, {"LATER": later}, episode_id)
        self.assertEqual(denied["reason_code"], "ASSET_NOT_EXIST")
        proxy = series("PROXY", start, end)
        consent = ProxyConsent(
            "LATER",
            episode_id,
            "PROXY",
            "Test proxy",
            "SYNTHETIC",
            "Coverage-only conformance mapping",
            (start, end),
            "The proxy is not the submitted asset.",
            provenance="TEST_ONLY",
            return_basis=ReturnBasis.TOTAL_RETURN,
        )
        allowed = historical_replay(
            portfolio,
            {"LATER": later, "PROXY": proxy},
            episode_id,
            proxy_consents=(consent,),
        )
        self.assertEqual(allowed["status"], "OK")
        self.assertEqual(allowed["quality_flags"], ["USES_PROXY"])
        self.assertEqual(allowed["proxy_metadata"][0]["proxy_asset_id"], "PROXY")
        self.assertEqual(allowed["proxy_metadata"][0]["return_basis"], "TOTAL_RETURN")


if __name__ == "__main__":
    unittest.main()
