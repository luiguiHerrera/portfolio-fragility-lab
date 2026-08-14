"""Local-first Python product surface for Portfolio Fragility Lab."""

from .api import analyze, replay, stress, validate
from .inputs import PortfolioInputError
from .result import AnalysisResult

__all__ = [
    "AnalysisResult",
    "PortfolioInputError",
    "analyze",
    "replay",
    "stress",
    "validate",
]

__version__ = "0.1.0"
