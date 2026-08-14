"""Inspect an observable correlated cluster hidden inside three holdings."""

from importlib.resources import files

from portfolio_fragility import analyze


data = files("portfolio_fragility").joinpath("example_data")
result = analyze(
    data.joinpath("portfolio.csv"),
    history=data.joinpath("history.csv"),
    reporting_currency="USD",
)

for group in result.clusters["clusters"]:
    print(group["cluster_id"], group["asset_ids"], group["capital_weight"])

print("Clusters describe sample co-movement; they are not causal factors.")
