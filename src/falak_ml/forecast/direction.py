# SPDX-License-Identifier: SUL-1.0
"""Forecasts changes from the last released target with direct classifiers."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import ensemble

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast.regression import _training


def _classify(
    estimator: Any,
    design: features.Array,
    moves: features.Array,
    current: features.Array,
) -> np.ndarray:
    """Fits a fresh classifier unless all training examples agree."""
    labels = np.sign(moves).astype(int).ravel()
    if np.all(labels == labels[0]):
        return np.full(len(current), labels[0])
    model = base.clone(estimator)
    model.fit(design.reshape(-1, design.shape[-1]), labels)
    signs = np.asarray(model.predict(current))
    if (
        signs.shape != (len(current),)
        or signs.dtype.kind not in "iuf"
        or not np.isin(signs, (-1, 0, 1)).all()
    ):
        raise ValueError("Classifier must predict -1, 0 or 1 per series.")
    return signs


def _typical(moves: features.Array, signs: np.ndarray) -> features.Array:
    """Estimates the signed median change in each series' original units."""
    estimates = np.zeros(len(moves))
    for index, sign in enumerate(signs):
        matches = moves[index, np.sign(moves[index]) == sign]
        if matches.size:
            estimates[index] = np.median(matches)
    return estimates


@dataclasses.dataclass(frozen=True)
class _Direction(ForecasterBase):
    """Trains one pooled classifier for each distance from the history."""

    estimator: Any
    spec: features.Features
    calendar: bool

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Predicts levels for each supplied series and future period."""
        panel = features.make_panel(history, future, freq, self.calendar)
        required = self.spec.width + panel.horizon
        if panel.targets.shape[1] < required:
            raise ValueError(f"Need at least {required} observations per ID.")
        try:
            with np.errstate(over="raise", invalid="raise"):
                predictions = self._forecast(panel, history, future)
        except FloatingPointError as error:
            raise ValueError("Change exceeds numeric range.") from error
        panel.keys["prediction"] = predictions.ravel()
        return panel.keys.sort_index()

    def _forecast(
        self, panel: features.Panel, history: pd.DataFrame, future: pd.DataFrame
    ) -> features.Array:
        """Aligns features at t with the change and covariates at t + lead."""
        values = panel.targets
        size, count = values.shape
        start = self.spec.width - 1
        origins = self.spec.history(values)
        training = _training(
            history, future, values, origins, panel.known[:, :count]
        )
        levels = np.empty((size, panel.horizon))
        for lead in range(1, panel.horizon + 1):
            moves = values[:, lead:] - values[:, :-lead]
            eligible, keep = training.eligible(lead)
            if not eligible:
                raise ValueError(
                    f"No released training examples for lead {lead}."
                )
            design = np.concatenate(tuple(training.features(lead)), axis=2)
            changes = moves[:, start:]
            if keep is not None:
                design = design[keep]
                changes = changes[keep]
            current = np.column_stack(
                (origins[:, -1], panel.known[:, count + lead - 1])
            )
            signs = _classify(self.estimator, design, changes, current)
            levels[:, lead - 1] = values[:, -1] + _typical(moves, signs)
        return levels


def direction_model(
    estimator: Any = None,
    *,
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    calendar: bool = True,
) -> _Direction:
    """Builds direct classifiers for down, flat and up moves.

    Each forecast uses the last observed level plus the median historical
    change for its series, lead and predicted direction. If that direction
    has never occurred locally, the forecast repeats the last level.

    Args:
        estimator: Cloneable scikit-learn classifier. Defaults to a fixed-seed
            forest of 32 extremely randomized trees.
        lags: One-based lags. Lag one is the last observed target.
        windows: Window lengths for trailing means and population deviations.
        calendar: Include calendar features for the predicted date.

    Returns:
        A forecaster accepting history and future panels and keyword freq.
        Each series needs at least the longest lag or window plus the full
        number of forecast steps, including any reporting delay. For direct
        calls, use Panel.window(..., include_releases=True) to check the
        availability of historical features at each training origin.

    Raises:
        ValueError: For invalid lengths, missing features or a bad classifier.
        TypeError: If calendar is not a boolean.
    """
    if not isinstance(calendar, bool):
        raise TypeError("calendar must be a boolean.")
    spec = features.Features(
        tuple(_validation.positive(lag, "lag") for lag in lags),
        tuple(_validation.positive(width, "window") for width in windows),
        (),
        (),
    )
    if not (spec.lags or spec.windows):
        raise ValueError("Choose at least one lag or window.")
    if estimator is None:
        estimator = ensemble.ExtraTreesClassifier(
            n_estimators=32, random_state=0, n_jobs=1
        )
    if not isinstance(estimator, base.BaseEstimator) or not base.is_classifier(
        estimator
    ):
        raise ValueError("Expected a scikit-learn classifier instance.")
    return _Direction(estimator, spec, calendar)
