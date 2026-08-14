"""Stable, immutable public result values and strict JSON serialization."""

from __future__ import annotations

import json
from typing import Any


RESULT_SCHEMA_VERSION = "pfl-result/0.1.0"
METHODOLOGY_VERSION = "pfl-methodology/0.1.0"
SCENARIO_REGISTRY_VERSION = "pfl-scenario-registry/0.1.0"
RESULT_SECTION_NAMES = (
    "portfolio",
    "concentration",
    "risk",
    "clusters",
    "drawdown",
    "replay",
    "stress",
    "counterfactuals",
)


class AnalysisResult:
    """Immutable public result backed by a canonical strict-JSON snapshot.

    Every mapping returned by a property or :meth:`to_dict` is newly allocated,
    so callers cannot mutate the authoritative result snapshot.
    """

    __slots__ = ("_canonical_json",)

    def __init__(self, payload: dict[str, Any]) -> None:
        object.__setattr__(self, "_canonical_json", json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("AnalysisResult is immutable")

    def to_dict(self) -> dict[str, Any]:
        """Return a new plain-Python snapshot suitable for downstream code."""
        return json.loads(self._canonical_json)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize with stable keys and strict RFC-compatible numbers."""
        if indent is None:
            return self._canonical_json
        return json.dumps(
            self.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            indent=indent,
            sort_keys=True,
        )

    @property
    def status(self) -> str:
        return str(self.to_dict()["status"])

    @property
    def operation(self) -> str:
        return str(self.to_dict()["operation"])

    def _section(self, name: str) -> dict[str, Any]:
        value = self.to_dict()[name]
        if not isinstance(value, dict):
            raise TypeError(f"Result section {name!r} is not a mapping")
        return value

    @property
    def portfolio(self) -> dict[str, Any]:
        return self._section("portfolio")

    @property
    def concentration(self) -> dict[str, Any]:
        return self._section("concentration")

    @property
    def risk(self) -> dict[str, Any]:
        return self._section("risk")

    @property
    def clusters(self) -> dict[str, Any]:
        return self._section("clusters")

    @property
    def drawdown(self) -> dict[str, Any]:
        return self._section("drawdown")

    @property
    def replay(self) -> dict[str, Any]:
        return self._section("replay")

    @property
    def stress(self) -> dict[str, Any]:
        return self._section("stress")

    @property
    def counterfactuals(self) -> dict[str, Any]:
        return self._section("counterfactuals")

    @property
    def availability(self) -> dict[str, Any]:
        return self._section("availability")

    def __repr__(self) -> str:
        payload = self.to_dict()
        return (
            f"AnalysisResult(operation={payload['operation']!r}, "
            f"status={payload['status']!r}, "
            f"assets={len(payload['portfolio'].get('asset_ids', []))})"
        )


def unavailable_section(reason_code: str, message: str) -> dict[str, Any]:
    return {
        "status": "UNAVAILABLE",
        "reason_code": reason_code,
        "message": message,
        "affected_asset_ids": [],
        "required": {},
        "observed": {},
    }


def result_payload(operation: str, *, status: str = "OK") -> dict[str, Any]:
    unavailable = unavailable_section("NOT_REQUESTED", "This calculation was not requested.")
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "methodology_version": METHODOLOGY_VERSION,
        "scenario_registry_version": SCENARIO_REGISTRY_VERSION,
        "operation": operation,
        "status": status,
        "portfolio": unavailable.copy(),
        "concentration": unavailable.copy(),
        "risk": unavailable.copy(),
        "clusters": unavailable.copy(),
        "drawdown": unavailable.copy(),
        "replay": unavailable.copy(),
        "stress": unavailable.copy(),
        "counterfactuals": unavailable.copy(),
        "availability": {"sections": [], "warnings": []},
    }


def _aggregate_status(payload: dict[str, Any]) -> str:
    """Apply public result-status precedence without changing section semantics.

    An already non-OK operation status remains authoritative.  For an otherwise
    successful partial result, structural ``INVALID_INPUT`` in any request-validity
    section dominates ``OK``.  Other typed section unavailability remains partial
    and does not erase valid weight-only results.
    """
    current = str(payload["status"])
    if current != "OK":
        return current
    section_names = RESULT_SECTION_NAMES + (("validation",) if "validation" in payload else ())
    if any(
        isinstance(payload.get(name), dict)
        and payload[name].get("reason_code") == "INVALID_INPUT"
        for name in section_names
    ):
        return "UNAVAILABLE"
    return current


def finish_result(payload: dict[str, Any]) -> AnalysisResult:
    payload["status"] = _aggregate_status(payload)
    payload["availability"]["sections"] = [
        {
            "section": name,
            "status": payload[name]["status"],
            "reason_code": payload[name].get("reason_code"),
        }
        for name in RESULT_SECTION_NAMES
    ]
    return AnalysisResult(payload)
