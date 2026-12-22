# SPDX-License-Identifier: SUL-1.0
"""Select ensemble weights on released outcomes from a new panel."""

import copy

import pandas as pd

from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_panel as panel
from falak_ml.forecast import _predictor_stages as stages
from falak_ml.forecast import _short_series
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor


def adapt_predictor(
    predictor: Predictor,
    data: DataSource,
    *,
    windows: int,
    step: int | None = None,
    ensemble_size: int = 10,
) -> Predictor:
    """Learn new ensemble votes by replaying forecasts on unseen series.

    Args:
        predictor: Fitted source predictor. Its state remains unchanged.
        data: History for new IDs, including the final selection windows.
        windows: Number of trailing windows for selecting weights.
        step: Separation of origins in periods. Defaults to one horizon.
        ensemble_size: Number of greedy votes across transferred models.

    Returns:
        A predictor ready for the next horizon on the new panel. Selection
        scores are in-sample for the new votes. Calibration is cleared.
    """
    if not isinstance(predictor, Predictor):
        raise TypeError("Expected a fitted Predictor")
    size = _validation.positive(ensemble_size, "ensemble_size")
    # The replay is isolated from the source, including its selection reports.
    # pylint: disable=protected-access
    config = predictor._config
    _short_series.reject(predictor, "adapt_predictor")
    rows, state = panel.replay_target(
        config, predictor._state, data, windows, step
    )
    config = config.scaled(state.history)
    rows = rows.loc[rows["model"] != "ensemble"].reset_index(drop=True)
    rows, counts, _ = stages.select(rows, size, config.objective, None)
    blend = fitting.combine(stages.frames(rows), counts)
    result = copy.copy(predictor)
    result._config = config
    result._fit = fitting.Fit(
        state.history,
        state.recipes,
        state.members,
        pd.concat([rows, blend], ignore_index=True),
        counts,
        report=None,
    )
    return result
