# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, timeseries/models/autogluon_tabular/
# mlforecast.py, DirectTabularModel._mask_df. Changes include a configurable
# seed, resampling for short histories, explicit leads, release checks and
# array indexing for both training and direct prediction.
"""Fits one pooled direct regressor with randomly hidden target lags."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base, ensemble

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._validation import positive
from falak_ml.forecast.regression import _aligned_inputs, _checked


def _sample_hidden(target: np.ndarray, horizon: int, seed: int) -> np.ndarray:
    """Chooses a simulated lead for each historical target after the first."""
    rng = np.random.default_rng(seed=seed)
    num_hidden = rng.integers(0, horizon, size=len(target))
    # Every simulated origin needs at least one preceding observation.
    # Redraw invalid leads only, keeping the distribution uniform.
    invalid = num_hidden >= target
    if invalid.any():
        num_hidden[invalid] = rng.integers(0, target[invalid])
    return num_hidden


def _lag_design(
    values: np.ndarray,
    lags: np.ndarray,
    items: np.ndarray,
    target: np.ndarray,
    num_hidden: np.ndarray,
) -> np.ndarray:
    """Uses only observed target lags that precede each simulated origin."""
    mask = num_hidden[:, None] < lags[None]
    index = target[:, None] - lags[None]
    # Mask before gathering. Neither future positions nor negative indices
    # may be read from the target array.
    mask &= index >= 0
    rows, cols = np.nonzero(mask)
    design = np.full(index.shape, np.nan)
    design[rows, cols] = values[items[rows], index[rows, cols]]
    return design


def _batch(
    training: _pooled.Training,
    lags: np.ndarray,
    horizon: int,
    seed: int,
    latest: bool,
) -> _pooled.Batch:
    """Builds at most one example per target, with a strict as-of cutoff."""
    size, count = training.targets.shape
    items = np.repeat(np.arange(size), count - 1)
    target = np.tile(np.arange(1, count), size)
    hidden = _sample_hidden(target, horizon, seed)
    origin = target - hidden
    if training.dates is not None:
        cutoff = training.availability_dates[origin]
        keep = np.ones(len(items), dtype=bool)
        if training.known_at is not None:
            keep &= training.known_at[items, target] < cutoff
        if training.releases is not None:
            keep &= training.releases[items, origin - 1] < cutoff
        items, target = items[keep], target[keep]
        hidden, origin = hidden[keep], origin[keep]
    if items.size == 0:
        raise ValueError("No released examples for sampled forecast leads.")

    parts = [
        _lag_design(training.targets, lags, items, target, hidden),
        hidden + 1,
    ]
    if latest:
        parts.append(training.targets[items, origin - 1])
    if training.past is not None:
        parts.append(training.past[items, origin - 1])
    if training.static is not None:
        parts.append(training.static[items])
    parts.append(training.known[items, target])
    labels = training.targets[items, target]
    return _pooled.Batch(np.column_stack(parts), labels, [])


@dataclasses.dataclass(frozen=True)
class _MaskedTabular(ForecasterBase):
    """Forecasts every requested lead from one common published history."""

    estimator: Any
    lags: tuple[int, ...]
    seed: int
    calendar: bool
    latest: bool = False  # as in files saved before this option

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Trains on sampled leads and predicts all future rows at once."""
        panel = features.make_panel(history, future, freq, self.calendar)
        values = panel.targets
        size, count = values.shape
        horizon = panel.horizon
        if count < 2:
            raise ValueError("Need at least two observations per ID.")
        training, inputs = _aligned_inputs(
            history, future, values, values[:, :, None], panel.known
        )
        lags = np.asarray(self.lags, dtype=np.int64)
        batch = _batch(training, lags, horizon, self.seed, self.latest)
        learner = batch.fit(self.estimator)
        items = np.repeat(np.arange(size), horizon)
        hidden = np.tile(np.arange(horizon), size)
        parts = [
            _lag_design(values, lags, items, count + hidden, hidden),
            hidden + 1,
        ]
        if self.latest:
            parts.append(values[items, -1])
        design = np.column_stack((*parts, inputs[items, hidden]))
        panel.keys["prediction"] = _checked(learner, design)
        return panel.keys.sort_index()


def _positions(lags: abc.Sequence[int]) -> tuple[int, ...]:
    """Checks the lags before they index an array."""
    checked = tuple(positive(value, "lag") for value in lags)
    if (
        not checked
        or len(set(checked)) != len(checked)
        or max(checked) > np.iinfo(np.int64).max
    ):
        raise ValueError("Expected distinct positive 64-bit lags.")
    return checked


def masked_tabular(
    estimator: Any = None,
    *,
    lags: abc.Sequence[int] = (1, 2, 7, 14),
    seed: int = 123,
    calendar: bool = True,
    latest: bool = True,
) -> _MaskedTabular:
    """Creates a pooled direct model with randomized lead masking for run().

    Each training target receives one randomly selected forecast lead. A
    lag smaller than that lead would require a future observation and is
    set to NaN. Publication checks apply before fitting. A late observation
    can remove the whole example. Prediction uses the exact lead at every
    target date, including any bridge over unpublished labels.

    Args:
        estimator: Cloneable scikit-learn regressor that accepts missing
            features. Defaults to a seeded random forest.
        lags: Distinct positive target-relative lags in calendar periods.
        seed: Unsigned 32-bit seed for lead sampling and the default forest.
        calendar: Whether to include calendar features for target dates.
        latest: Whether to include the last value before each forecast
            starts. It is known at every lead, unlike the shorter lags.

    Returns:
        A forecaster for run() on series with a common calendar.
    """
    checked = _positions(lags)
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer.")
    if not isinstance(calendar, bool) or not isinstance(latest, bool):
        raise TypeError("calendar and latest must be booleans.")
    if estimator is None:
        estimator = ensemble.RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=int(seed)
        )
    if not isinstance(estimator, base.BaseEstimator) or not base.is_regressor(
        estimator
    ):
        raise TypeError("Expected a scikit-learn regressor.")
    return _MaskedTabular(estimator, checked, int(seed), calendar, latest)
