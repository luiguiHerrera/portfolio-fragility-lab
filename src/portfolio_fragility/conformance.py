"""Executable runner for the frozen language-neutral conformance contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from . import __version__
from .clustering import behaviour_clusters
from .concentration import concentration_metrics
from .counterfactual import change_holding, remove_holding
from .drawdown import drawdown_analysis, static_share_path
from .risk import portfolio_risk
from .replay import historical_asset_availability
from .stress import direct_stress
from .validation import neumaier_sum, normalize_weights


def canonicalize_for_json(value: Any) -> Any:
    """Reject non-finite values and serialize signed zero canonically as integer zero."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite numbers are forbidden")
        return 0 if value == 0.0 else value
    if isinstance(value, list):
        return [canonicalize_for_json(item) for item in value]
    if isinstance(value, tuple):
        return [canonicalize_for_json(item) for item in value]
    if isinstance(value, dict):
        return {key: canonicalize_for_json(item) for key, item in value.items()}
    return value


def _project_normalized(inputs: dict[str, Any]) -> tuple[list[str], list[float]]:
    normalized = normalize_weights(
        (holding["asset_id"], holding["raw_weight"]) for holding in inputs["holdings"]
    )
    if normalized["status"] != "OK":
        raise ValueError(normalized["message"])
    return normalized["asset_ids"], normalized["normalized_weights"]


def execute_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    fixture_id = fixture["fixture_id"]
    inputs = fixture["inputs"]
    if fixture_id == "WEIGHTS_CONCENTRATION_001":
        asset_ids, weights = _project_normalized(inputs)
        return concentration_metrics(asset_ids, weights)
    if fixture_id == "RISK_KERNEL_001":
        return portfolio_risk(
            inputs["asset_ids"], inputs["normalized_weights"], inputs["annual_covariance"]
        )
    if fixture_id == "STATIC_SHARE_DRAWDOWN_001":
        return static_share_path(
            inputs["asset_ids"],
            inputs["normalized_weights"],
            inputs["dates"],
            inputs["values"],
        )
    if fixture_id == "DRAWDOWN_TIMING_001":
        return drawdown_analysis(inputs["dates"], inputs["wealth"])
    if fixture_id == "DIRECT_STRESS_001":
        return direct_stress(
            inputs["asset_ids"], inputs["normalized_weights"], inputs["resolved_direct_shocks"]
        )
    if fixture_id == "REMOVE_CHANGE_001":
        removed = remove_holding(
            inputs["asset_ids"], inputs["normalized_weights"], inputs["remove_asset_id"]
        )
        changed = change_holding(
            inputs["asset_ids"],
            inputs["normalized_weights"],
            inputs["change"]["asset_id"],
            inputs["change"]["target_normalized_weight"],
        )
        if removed["status"] != "OK":
            return removed
        if changed["status"] != "OK":
            return changed
        return {
            "status": "OK",
            "remove_B_weights": removed["normalized_weights"],
            "change_A_to_0_2_weights": changed["normalized_weights"],
            "quality_flags": [],
        }
    if fixture_id == "CLUSTER_COMPLETE_LINKAGE_001":
        return behaviour_clusters(
            inputs["asset_ids"],
            inputs["normalized_weights"],
            inputs["correlation"],
            observation_count=inputs["observation_count"],
        )
    if fixture_id == "UNAVAILABLE_ASSET_NOT_EXIST_001":
        return historical_asset_availability(
            inputs["positive_weight_asset_ids"],
            inputs["asset_inception_dates"],
            inputs["episode_id"],
            proxy_opt_in=inputs["proxy_opt_in"],
        )
    raise ValueError(f"No executor for canonical fixture {fixture_id}")


def _numeric_tolerance(contract: dict[str, Any], comparison: dict[str, Any]) -> tuple[float, float] | None:
    tolerance_class = comparison["default_tolerance_class"]
    if tolerance_class == "EXACT":
        return None
    tolerance = contract["default_tolerances"][tolerance_class]
    return float(tolerance["absolute"]), float(tolerance["relative"])


def _field_tolerance(
    path: str,
    default: tuple[float, float] | None,
    field_overrides: dict[str, Any],
) -> tuple[float, float] | None:
    for contract_path, override in field_overrides.items():
        suffix = contract_path.removeprefix("$.expected")
        normalized = "$" + suffix if contract_path.startswith("$.expected") else contract_path
        pattern = re.escape(normalized).replace(r"\[\*\]", r"\[\d+\]")
        if re.fullmatch(pattern, path):
            if override == "EXACT":
                return None
            return float(override["absolute"]), float(override["relative"])
    return default


def _check_invariants(fixture: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    fixture_id = fixture["fixture_id"]
    failures: list[str] = []
    if fixture_id == "WEIGHTS_CONCENTRATION_001":
        if abs(neumaier_sum(actual["normalized_weights"]) - 1.0) > 1e-12:
            failures.append("sum(normalized_weights)=1 within 1e-12")
        if abs(actual["effective_holdings"] - 1.0 / actual["hhi"]) > 1e-12:
            failures.append("effective_holdings=1/hhi")
    elif fixture_id == "RISK_KERNEL_001":
        if abs(neumaier_sum(actual["component_contribution"]) - actual["portfolio_volatility"]) > 1e-10:
            failures.append("sum(component_contribution)=portfolio_volatility within 1e-10")
        if abs(neumaier_sum(actual["percentage_contribution"]) - 1.0) > 1e-10:
            failures.append("sum(percentage_contribution)=1 within 1e-10")
    elif fixture_id == "STATIC_SHARE_DRAWDOWN_001":
        if abs(actual["wealth"][0] - 1.0) > 1e-10:
            failures.append("wealth[0]=1")
        if abs(actual["total_return"] - (actual["wealth"][-1] - 1.0)) > 1e-10:
            failures.append("total_return=wealth[last]-1")
    elif fixture_id == "DIRECT_STRESS_001":
        if abs(neumaier_sum(actual["asset_contributions"]) - actual["portfolio_stress_return"]) > 1e-10:
            failures.append("sum(asset_contributions)=portfolio_stress_return")
        if abs(actual["stressed_portfolio_value_per_unit"] - (1.0 + actual["portfolio_stress_return"])) > 1e-10:
            failures.append("stressed_portfolio_value_per_unit=1+portfolio_stress_return")
    elif fixture_id == "REMOVE_CHANGE_001":
        if abs(neumaier_sum(actual["remove_B_weights"]) - 1.0) > 1e-12:
            failures.append("sum(remove_B_weights)=1")
        if abs(neumaier_sum(actual["change_A_to_0_2_weights"]) - 1.0) > 1e-12:
            failures.append("sum(change_A_to_0_2_weights)=1")
    return failures


def _compare(
    expected: Any,
    actual: Any,
    tolerance: tuple[float, float] | None,
    path: str,
    failures: list[dict[str, Any]],
    fixture_id: str,
    field_overrides: dict[str, Any],
) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            failures.append(
                {
                    "fixture_id": fixture_id,
                    "json_path": path,
                    "expected": sorted(expected),
                    "actual": sorted(actual) if isinstance(actual, dict) else actual,
                    "absolute_error": None,
                    "relative_error": None,
                    "tolerance": "EXACT",
                }
            )
            return
        for key in expected:
            _compare(
                expected[key],
                actual[key],
                tolerance,
                f"{path}.{key}",
                failures,
                fixture_id,
                field_overrides,
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            failures.append(
                {
                    "fixture_id": fixture_id,
                    "json_path": path,
                    "expected": expected,
                    "actual": actual,
                    "absolute_error": None,
                    "relative_error": None,
                    "tolerance": "EXACT",
                }
            )
            return
        for index, value in enumerate(expected):
            _compare(
                value,
                actual[index],
                tolerance,
                f"{path}[{index}]",
                failures,
                fixture_id,
                field_overrides,
            )
        return
    effective_tolerance = _field_tolerance(path, tolerance, field_overrides)
    if (
        effective_tolerance is not None
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        absolute_error = abs(float(actual) - float(expected))
        relative_error = absolute_error / abs(float(expected)) if expected else absolute_error
        allowed = effective_tolerance[0] + effective_tolerance[1] * abs(float(expected))
        if not math.isfinite(float(actual)) or absolute_error > allowed:
            failures.append(
                {
                    "fixture_id": fixture_id,
                    "json_path": path,
                    "expected": expected,
                    "actual": actual,
                    "absolute_error": absolute_error,
                    "relative_error": relative_error,
                    "tolerance": {
                        "absolute": effective_tolerance[0],
                        "relative": effective_tolerance[1],
                    },
                }
            )
        return
    if (
        effective_tolerance is None
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        if type(actual) is not type(expected) or actual != expected:
            failures.append(
                {
                    "fixture_id": fixture_id,
                    "json_path": path,
                    "expected": expected,
                    "actual": actual,
                    "absolute_error": abs(float(actual) - float(expected)),
                    "relative_error": None,
                    "tolerance": "EXACT",
                }
            )
        return
    if actual != expected:
        failures.append(
            {
                "fixture_id": fixture_id,
                "json_path": path,
                "expected": expected,
                "actual": actual,
                "absolute_error": None,
                "relative_error": None,
                "tolerance": "EXACT",
            }
        )


def run_conformance(contract_path: str | Path) -> dict[str, Any]:
    path = Path(contract_path)
    payload = path.read_bytes()
    contract = json.loads(payload)
    failures: list[dict[str, Any]] = []
    fixtures = contract["canonical_examples"]
    for fixture in fixtures:
        try:
            actual = canonicalize_for_json(execute_fixture(fixture))
        except Exception as error:  # Report fixture execution failures structurally.
            failures.append(
                {
                    "fixture_id": fixture["fixture_id"],
                    "json_path": "$",
                    "expected": fixture["expected"],
                    "actual": {"execution_error": f"{type(error).__name__}: {error}"},
                    "absolute_error": None,
                    "relative_error": None,
                    "tolerance": "EXACT",
                }
            )
            continue
        tolerance = _numeric_tolerance(contract, fixture["comparison"])
        _compare(
            fixture["expected"],
            actual,
            tolerance,
            "$",
            failures,
            fixture["fixture_id"],
            fixture["comparison"].get("field_overrides", {}),
        )
        for invariant in _check_invariants(fixture, actual):
            failures.append(
                {
                    "fixture_id": fixture["fixture_id"],
                    "json_path": "$.invariants",
                    "expected": "PASS",
                    "actual": invariant,
                    "absolute_error": None,
                    "relative_error": None,
                    "tolerance": "EXACT",
                }
            )
    return {
        "implementation_name": "portfolio-fragility-python",
        "implementation_version": __version__,
        "schema_version": contract["schema_version"],
        "methodology_version": contract["methodology_version"],
        "scenario_registry_version": contract["scenario_registry_version"],
        "fixture_set_digest_sha256": hashlib.sha256(payload).hexdigest(),
        "total": len(fixtures),
        "passed": len(fixtures) - len({failure["fixture_id"] for failure in failures}),
        "failed": len({failure["fixture_id"] for failure in failures}),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    arguments = parser.parse_args()
    report = run_conformance(arguments.contract)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
