import json
from pathlib import Path
import unittest

from portfolio_fragility.conformance import canonicalize_for_json, run_conformance


CONTRACT = Path(__file__).parents[1] / "fixtures/contracts/pfl-conformance-fixture-contract-v0.1.json"


class ConformanceTests(unittest.TestCase):
    def test_all_frozen_canonical_examples_pass(self):
        report = run_conformance(CONTRACT)
        self.assertEqual(report["total"], 8)
        self.assertEqual(report["passed"], 8)
        self.assertEqual(report["failed"], 0)
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["methodology_version"], "pfl-methodology/0.1.0")
        self.assertEqual(report["scenario_registry_version"], "pfl-scenario-registry/0.1.0")
        self.assertEqual(len(report["fixture_set_digest_sha256"]), 64)

    def test_report_is_strict_json_without_non_finite_values(self):
        encoded = json.dumps(run_conformance(CONTRACT), allow_nan=False, sort_keys=True)
        self.assertEqual(json.loads(encoded)["failed"], 0)
        self.assertEqual(canonicalize_for_json([-0.0, 0.0]), [0, 0])
        with self.assertRaises(ValueError):
            canonicalize_for_json(float("nan"))

    def test_fixture_vectors_remain_test_only_metadata(self):
        contract = json.loads(CONTRACT.read_text())
        for vector in contract["conformance_scenario_vectors"]:
            self.assertEqual(vector["vector_role"], "CONFORMANCE_TEST_VECTOR_ONLY")
            self.assertFalse(vector["production_default"])
            self.assertFalse(vector["forecast"])
            self.assertFalse(vector["recommendation"])


if __name__ == "__main__":
    unittest.main()
