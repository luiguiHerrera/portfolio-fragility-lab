"""Check the candidate against the independent JSONL oracle and emit cross-language results."""

import argparse
import json
import math
from pathlib import Path

from portfolio_fragility.observed_metrics import observed_covariance_stress, observed_risk
from portfolio_fragility.risk import portfolio_risk


def run(corpus, cross):
    errors = {}
    counts = {"cases": 0, "previous_base_comparable": 0, "previous_stress_comparable": 0,
              "undefined_stress": 0, "constant_cases": 0}

    def close(label, actual, expected, case):
        if isinstance(expected, list):
            assert len(actual) == len(expected), (label, case)
            for observed, target in zip(actual, expected, strict=True):
                close(label, observed, target, case)
            return
        assert math.isfinite(actual) and math.isfinite(expected), (label, case)
        error = abs(actual - expected)
        errors[label] = max(errors.get(label, 0), error)
        assert error <= 1e-10 + 1e-9 * abs(expected), (label, case, actual, expected)

    def check_risk(label, result, expected, case):
        if expected is None:
            assert result["reason_code"] == "ZERO_PORTFOLIO_VOLATILITY", (label, case)
            return
        assert result["status"] == "OK", (label, case, result)
        for actual, key in (("portfolio_variance", "variance"), ("portfolio_volatility", "volatility"),
                            ("diversification_ratio", "diversification"), ("marginal_contribution", "marginal"),
                            ("component_contribution", "component"), ("percentage_contribution", "percentage")):
            close(label + "_" + key, result[actual], expected[key], case)

    for line in corpus:
        vector = json.loads(line)
        case = vector["id"]
        ids = [f"A{i:02}" for i, _ in enumerate(vector["weights"])]
        weights = vector["weights"]
        covariance = vector["covariance"]
        expected_stress = vector["stressed_risk"]
        counts["cases"] += 1
        counts["constant_cases"] += 0 in vector["volatility"]
        previous = portfolio_risk(ids, weights, covariance)
        base = observed_risk(ids, weights, covariance)["risk"]
        check_risk("base", base, vector["risk"], case)
        if previous["status"] == base["status"] == "OK":
            counts["previous_base_comparable"] += 1
            close("previous_base_volatility", base["portfolio_volatility"], previous["portfolio_volatility"], case)
        stress = observed_covariance_stress(ids, weights, covariance, vector["multiplier"], vector["convergence"])
        assert stress["status"] == "OK", (case, stress)
        matrix = stress["stressed_covariance"]
        assert all(cell == matrix[j][i] for i, row in enumerate(matrix) for j, cell in enumerate(row)), case
        close("stress_covariance", matrix, vector["stressed"], case)
        risk = stress["metrics"]["risk"]
        check_risk("stress", risk, expected_stress, case)
        old_stress_risk = portfolio_risk(ids, weights, matrix)
        if expected_stress is None:
            counts["undefined_stress"] += 1
        elif old_stress_risk["status"] == "OK":
            counts["previous_stress_comparable"] += 1
            close("previous_stress_volatility", risk["portfolio_volatility"], old_stress_risk["portfolio_volatility"], case)
        alt = observed_risk(ids, vector["alternate"], covariance)["risk"]
        check_risk("alternate", alt, vector["alternate_risk"], case)
        if cross:
            cross.write(json.dumps({"id": case, "base": base, "stress": risk, "alternate": alt}, allow_nan=False) + "\n")

    assert counts["cases"] >= 10_000 and counts["previous_stress_comparable"] > 0, counts
    return {**counts, "max_absolute_errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--cross", type=Path)
    args = parser.parse_args()
    with args.corpus.open() as source:
        if args.cross:
            with args.cross.open("w") as cross_output:
                print(json.dumps(run(source, cross_output), indent=2))
        else:
            print(json.dumps(run(source, None), indent=2))
