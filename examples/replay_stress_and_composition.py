"""Keep historical replay, hypothetical stress, and downstream composition explicit."""

from importlib.resources import files

from portfolio_fragility import replay, stress


data = files("portfolio_fragility").joinpath("example_data")
historical = replay(
    data.joinpath("portfolio.csv"),
    data.joinpath("history.csv"),
    "COVID_CRASH",
    reporting_currency="USD",
)
hypothetical = stress(
    data.joinpath("portfolio.csv"),
    data.joinpath("stress.json"),
    reporting_currency="USD",
)

# Plain snapshots compose safely into other local Python workflows.
summary = {
    "historical_return": historical.replay["total_return"],
    "hypothetical_return": hypothetical.stress["portfolio_stress_return"],
    "historical_semantics": historical.replay["semantics"],
    "hypothetical_semantics": hypothetical.stress["semantics"],
}
print(summary)
