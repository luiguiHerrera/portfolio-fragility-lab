"""Local-first Python product surface for Portfolio Fragility Lab."""

from .api import analyze, replay, stress, validate
from .inputs import PortfolioInputError
from .market_data import (
    AcquiredHistory,
    DataBasis,
    MarketDataBundle,
    MarketDataError,
    export_bundle,
    make_bundle,
)
from .result import AnalysisResult
from .yahoo import YahooSource, fetch_history

__all__ = [
    "AnalysisResult",
    "AcquiredHistory",
    "DataBasis",
    "MarketDataBundle",
    "MarketDataError",
    "PortfolioInputError",
    "YahooSource",
    "analyze",
    "export_bundle",
    "fetch_history",
    "make_bundle",
    "replay",
    "stress",
    "validate",
]

__version__ = "0.1.0"
