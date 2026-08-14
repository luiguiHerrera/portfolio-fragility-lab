"""Simple offline portfolio analysis through the public API."""

from importlib.resources import files

from portfolio_fragility import analyze


data = files("portfolio_fragility").joinpath("example_data")
result = analyze(
    data.joinpath("portfolio.csv"),
    history=data.joinpath("history.csv"),
    reporting_currency="USD",
)

print(result)
print("Effective holdings:", result.concentration["effective_holdings"])
print("Annual volatility:", result.risk["portfolio_volatility"])
