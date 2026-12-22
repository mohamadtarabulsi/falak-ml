# SPDX-License-Identifier: SUL-1.0
"""Relearn a predictor's blend from newly released observations."""

import copy

import numpy as np

from falak_ml.forecast import _live_journal
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _series_split
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor


def refresh_predictor(
    predictor: Predictor,
    data: DataSource,
    *,
    windows: int = 3,
    step: int | None = None,
    calibration_windows: int = 0,
    ensemble_size: int = 10,
) -> Predictor:
    """Selects fresh ensemble weights and refits the completed candidates.

    Rolling fits may use earlier observations for training. All selection and
    calibration targets must belong to the new batch. Previous validation
    scores, votes and calibration errors are discarded. A model that fit
    preferred stays unless the new dates clearly favor a blend.

    Args:
        predictor: Fitted predictor whose inputs, recipes and objective to use.
        data: Contiguous observations for every active ID starting at the
            predictor's current origin. Provide the same features as for fit.
        windows: Number of new validation origins for selecting weights.
        step: Distance between validation origins. Defaults to the horizon.
        calibration_windows: Number of disjoint horizon blocks to withhold
            after validation for new intervals and quantiles. Zero clears
            calibration, including any inherited from a source panel.
        ensemble_size: Maximum greedy blend iterations. Use one to select
            a single candidate.

    Returns:
        A new predictor fitted to the enlarged history. The input predictor
        stays at its original forecast origin.

    Raises:
        ValueError: If the batch violates update constraints or cannot support
            all requested windows with the observed publication delays.
    """
    if not isinstance(predictor, Predictor):
        raise TypeError("Expected a fitted Predictor")
    windows = _validation.positive(windows, "windows")
    if (
        not isinstance(calibration_windows, (int, np.integer))
        or isinstance(calibration_windows, (bool, np.timedelta64))
        or calibration_windows < 0
    ):
        raise ValueError("calibration_windows must be a nonnegative integer")

    # Predictor.update replaces the fit atomically and checks IDs, static
    # features, calendars and release times on a private copy of each member.
    cutoff = predictor.origin
    result = copy.copy(predictor).update(data)
    # Reuse fit's exact release-aware boundary before running any trials.
    # pylint: disable=protected-access
    state = result._state
    horizon = result._config.horizon
    step = horizon if step is None else _validation.positive(step, "step")
    # The state keeps short and ended series beside the shared history.
    rows = _series_split.together(state)
    history, _, _ = _series_split.split(result._config, rows)
    prefix = plan.selection_history(history, int(calibration_windows) * horizon)
    # pylint: enable=protected-access
    required = horizon + (windows - 1) * step
    fresh = prefix["ds"].ge(cutoff).groupby(prefix["unique_id"]).sum()
    if fresh.min() < required:
        raise ValueError(
            f"Need {required} new validation dates per ID before calibration "
            f"after accounting for release delays, found {fresh.min()}"
        )
    return result.fit(
        rows,
        state.recipes,
        windows=windows,
        step=step,
        calibration_windows=calibration_windows,
        ensemble_size=ensemble_size,
        prefer=_live_journal.favorite(state),
    )
