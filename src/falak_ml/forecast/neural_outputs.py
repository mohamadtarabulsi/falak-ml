# SPDX-License-Identifier: SUL-1.0
"""Direct conditional quantile forecasts from neural recipes or weights."""

import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast.neural import FittedNeural
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.neural import _backend


def neural_quantiles(model: _Neural | FittedNeural) -> Forecaster:
    """Exposes trained quantiles to probabilistic without path simulation.

    Args:
        model: A recipe or frozen network with likelihood="quantile".

    Returns:
        A probabilistic forecaster that uses median feedback when the next
        prediction needs earlier outcomes. For marginal forecasts that include
        uncertainty from those outcomes, use neural_samples instead.

    Raises:
        ValueError: If model lacks a trained quantile head.
    """
    recipe = model.recipe if isinstance(model, FittedNeural) else model
    if not isinstance(recipe, _Neural) or recipe.likelihood != "quantile":
        raise ValueError("Train with likelihood='quantile'")

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Generates the full block, including any publication gap."""
        grid, network = model.prepare_network(history, future, freq=freq)
        return _backend().quantiles(recipe, network, grid)

    return forecast
