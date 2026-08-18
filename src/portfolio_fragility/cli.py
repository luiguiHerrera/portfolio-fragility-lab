"""Offline command-line interface for Portfolio Fragility Lab."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.resources import files
from typing import Any

from .api import analyze, replay, stress, validate
from .inputs import PortfolioInputError
from .market_data import DataBasis, MarketDataError, export_bundle, make_bundle
from .replay import HISTORICAL_EPISODES
from .result import AnalysisResult, finish_result, result_payload
from .yahoo import fetch_history


class _CliArgumentError(ValueError):
    def __init__(self, parser: argparse.ArgumentParser, message: str) -> None:
        super().__init__(message)
        self.parser = parser


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _CliArgumentError(self, message)


def _add_common(parser: argparse.ArgumentParser, *, history: bool = False) -> None:
    parser.add_argument("portfolio", help="Local portfolio CSV or JSON file.")
    parser.add_argument(
        "--reporting-currency",
        help="Explicit ISO-4217 reporting currency (or declare it in portfolio JSON).",
    )
    if history:
        parser.add_argument("--history", required=True, help="Local history CSV or JSON file.")
        parser.add_argument("--fx", help="Optional local FX CSV or JSON file.")
        parser.add_argument(
            "--price-only-opt-in",
            action="append",
            default=[],
            metavar="ASSET",
            help="Explicitly accept split-adjusted price return for this asset; repeat as needed.",
        )
    parser.add_argument(
        "--format",
        choices=("human", "json"),
        default="human",
        help="Output format (default: human).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="pfl",
        description=(
            "Deterministic local portfolio fragility analysis with an explicitly invoked, "
            "optional local market-data connector."
        ),
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze_parser = commands.add_parser("analyze", help="Analyze concentration and supplied history.")
    _add_common(analyze_parser)
    analyze_parser.add_argument("--history", help="Optional local history CSV or JSON file.")
    analyze_parser.add_argument("--fx", help="Optional local FX CSV or JSON file.")
    analyze_parser.add_argument("--price-only-opt-in", action="append", default=[], metavar="ASSET")

    stress_parser = commands.add_parser("stress", help="Run an explicit hypothetical direct stress.")
    _add_common(stress_parser)
    stress_parser.add_argument("--shocks", required=True, help="JSON asset-to-shock mapping.")

    replay_parser = commands.add_parser("replay", help="Replay a frozen historical episode.")
    _add_common(replay_parser, history=True)
    replay_parser.add_argument("--episode", required=True, choices=sorted(HISTORICAL_EPISODES))

    validate_parser = commands.add_parser("validate", help="Validate local inputs and alignment.")
    _add_common(validate_parser)
    validate_parser.add_argument("--history", help="Optional local history CSV or JSON file.")
    validate_parser.add_argument("--fx", help="Optional local FX CSV or JSON file.")
    validate_parser.add_argument("--price-only-opt-in", action="append", default=[], metavar="ASSET")

    examples_parser = commands.add_parser("examples", help="List bundled offline example files.")
    examples_parser.add_argument("--format", choices=("human", "json"), default="human")

    fetch_parser = commands.add_parser(
        "fetch", help="Fetch daily history locally through an optional provider connector."
    )
    fetch_parser.add_argument("symbols", nargs="+", help="Exact provider symbols/listings.")
    fetch_parser.add_argument("--provider", choices=("yahoo",), default="yahoo")
    fetch_parser.add_argument("--start", help="Inclusive start date (YYYY-MM-DD).")
    fetch_parser.add_argument("--end", help="Inclusive end date (YYYY-MM-DD).")
    fetch_parser.add_argument(
        "--basis",
        choices=(DataBasis.ADJUSTED_PRICE.value, DataBasis.PRICE_ONLY.value),
        default=DataBasis.ADJUSTED_PRICE.value,
        help="Provider history mode; never implies PFL TOTAL_RETURN.",
    )
    fetch_parser.add_argument("--output", help="New local .json or .pfl-data.json file.")
    fetch_parser.add_argument("--format", choices=("human", "json"), default="human")
    return parser


def _human(result: AnalysisResult) -> str:
    payload = result.to_dict()
    lines = [
        f"Portfolio Fragility Lab — {payload['operation']}",
        f"Status: {payload['status']}",
    ]
    portfolio = payload["portfolio"]
    if portfolio["status"] == "OK":
        lines.append(
            f"Portfolio: {len(portfolio['asset_ids'])} assets in {portfolio['reporting_currency']}"
        )
    else:
        lines.append(
            f"Portfolio: UNAVAILABLE/{portfolio.get('reason_code')} — {portfolio.get('message')}"
        )
    if payload["operation"] == "validate" and "validation" in payload:
        validation = payload["validation"]
        lines.append(f"Portfolio input: {validation['portfolio']}")
        lines.append(f"History input: {validation['history']}")
        if validation["status"] != "OK":
            lines.append(
                f"Validation: UNAVAILABLE/{validation['reason_code']} — {validation['message']}"
            )
        return "\n".join(lines)
    concentration = payload["concentration"]
    if concentration["status"] == "OK":
        lines.append(f"Effective holdings: {concentration['effective_holdings']:.6f}")
        lines.append(f"HHI: {concentration['hhi']:.6f}")
    for section_name in ("risk", "clusters", "drawdown", "replay", "stress"):
        section = payload[section_name]
        if section["status"] != "OK":
            if section.get("reason_code") not in {"NOT_REQUESTED", "DATA_NOT_SUPPLIED"}:
                lines.append(
                    f"{section_name.capitalize()}: UNAVAILABLE/{section.get('reason_code')} — {section.get('message')}"
                )
            continue
        if section_name == "risk":
            lines.append(f"Annual volatility: {section['portfolio_volatility']:.6%}")
            lines.append(f"Diversification ratio: {section['diversification_ratio']:.6f}")
        elif section_name == "clusters":
            lines.append(
                f"Behaviour clusters: {section['cluster_count']} (largest capital share {section['largest_cluster_capital_share']:.2%})"
            )
        elif section_name == "drawdown":
            lines.append(f"Maximum drawdown: {section['analysis']['maximum_drawdown']:.2%}")
        elif section_name == "replay":
            lines.append(f"Episode: {section['episode_id']}")
            lines.append(f"Historical replay return: {section['total_return']:.2%}")
            lines.append(f"Maximum drawdown: {section['drawdown']['maximum_drawdown']:.2%}")
        elif section_name == "stress":
            lines.append(f"Hypothetical stress return: {section['portfolio_stress_return']:.2%}")
            lines.append(section["required_disclosure"])
    for warning in payload["availability"]["warnings"]:
        if payload["stress"].get("required_disclosure") == warning:
            continue
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def _error_payload(operation: str, error: PortfolioInputError) -> dict[str, Any]:
    payload = result_payload(operation, status="UNAVAILABLE")
    section = operation if operation in {"replay", "stress"} else "portfolio"
    payload[section] = error.to_dict()
    return finish_result(payload).to_dict()


def _json_requested(arguments: list[str]) -> bool:
    return any(
        argument == "--format=json"
        or (argument == "--format" and index + 1 < len(arguments) and arguments[index + 1] == "json")
        for index, argument in enumerate(arguments)
    )


def _requested_operation(arguments: list[str]) -> str:
    commands = {"analyze", "stress", "replay", "validate", "examples", "fetch"}
    return arguments[0] if arguments and arguments[0] in commands else "input"


def _example_payload() -> dict[str, Any]:
    root = files("portfolio_fragility").joinpath("example_data")
    names = ("portfolio.csv", "history.csv", "stress.json")
    return {
        "status": "OK",
        "files": [{"name": name, "path": str(root.joinpath(name))} for name in names],
        "commands": [
            "pfl analyze PORTFOLIO --history HISTORY --reporting-currency USD",
            "pfl replay PORTFOLIO --history HISTORY --episode COVID_CRASH --reporting-currency USD",
            "pfl stress PORTFOLIO --shocks STRESS --reporting-currency USD",
        ],
    }


def _fetch_error_payload(error: MarketDataError) -> dict[str, Any]:
    return {
        "schema_version": "pfl-data-error/0.1.0",
        "operation": "fetch",
        "status": "UNAVAILABLE",
        "error": error.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    raw_arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        arguments = parser.parse_args(raw_arguments)
    except _CliArgumentError as error:
        if _json_requested(raw_arguments):
            operation = _requested_operation(raw_arguments)
            error_type = MarketDataError if operation == "fetch" else PortfolioInputError
            failure = error_type(
                str(error),
                required={"cli_arguments": "valid arguments for the requested operation"},
                observed={"parse_error": str(error)},
            )
            payload = (
                _fetch_error_payload(failure)
                if operation == "fetch"
                else _error_payload(operation, failure)
            )
            print(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True))
        else:
            error.parser.print_usage(sys.stderr)
            print(f"{error.parser.prog}: error: {error}", file=sys.stderr)
        return 2
    if arguments.command == "examples":
        payload = _example_payload()
        if arguments.format == "json":
            print(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True))
        else:
            print("Bundled offline examples:")
            for item in payload["files"]:
                print(f"  {item['name']}: {item['path']}")
        return 0
    if arguments.command == "fetch":
        try:
            assets = tuple(
                fetch_history(
                    symbol,
                    provider=arguments.provider,
                    start=arguments.start,
                    end=arguments.end,
                    basis=arguments.basis,
                )
                for symbol in arguments.symbols
            )
            bundle = make_bundle(assets)
            output_path = export_bundle(bundle, arguments.output) if arguments.output else None
        except MarketDataError as error:
            if arguments.format == "json":
                print(json.dumps(_fetch_error_payload(error), allow_nan=False, indent=2, sort_keys=True))
            else:
                print(f"pfl fetch: UNAVAILABLE/{error.reason_code} — {error}", file=sys.stderr)
            provider_outcomes = {
                "PROVIDER_FAILURE",
                "PROVIDER_THROTTLED",
                "NO_OBSERVATIONS",
                "ASSET_NOT_EXIST",
                "MALFORMED_PROVIDER_DATA",
                "IDENTITY_AMBIGUOUS",
                "CURRENCY_UNKNOWN",
                "DUPLICATE_DATE",
                "UNSORTED_DATE",
            }
            return 1 if error.reason_code in provider_outcomes else 2
        if arguments.format == "json":
            print(bundle.to_json())
        else:
            for asset in bundle.assets:
                coverage = asset.coverage
                print(
                    f"{asset.user_symbol}: {asset.canonical_asset_id}, {asset.currency}, "
                    f"{asset.data_basis.value}, {coverage['observation_count']} observations "
                    f"({coverage['actual_start']} to {coverage['actual_end']})"
                )
            if output_path is not None:
                print(f"Wrote {output_path}")
            print("Analytical eligibility: UNAVAILABLE/RETURN_BASIS_NOT_AUTHORIZED")
        return 0
    try:
        keywords: dict[str, Any] = {"reporting_currency": arguments.reporting_currency}
        if arguments.command == "analyze":
            keywords.update(
                history=arguments.history,
                fx=arguments.fx,
                price_only_opt_in_asset_ids=tuple(arguments.price_only_opt_in),
            )
            result = analyze(arguments.portfolio, **keywords)
        elif arguments.command == "stress":
            result = stress(arguments.portfolio, arguments.shocks, **keywords)
        elif arguments.command == "replay":
            result = replay(
                arguments.portfolio,
                arguments.history,
                arguments.episode,
                fx=arguments.fx,
                price_only_opt_in_asset_ids=tuple(arguments.price_only_opt_in),
                **keywords,
            )
        else:
            result = validate(
                arguments.portfolio,
                history=arguments.history,
                fx=arguments.fx,
                price_only_opt_in_asset_ids=tuple(arguments.price_only_opt_in),
                **keywords,
            )
    except PortfolioInputError as error:
        if arguments.format == "json":
            print(
                json.dumps(
                    _error_payload(arguments.command, error),
                    allow_nan=False,
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(f"pfl: error: {error}", file=sys.stderr)
        return 2
    print(result.to_json() if arguments.format == "json" else _human(result))
    return 0 if result.status == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
