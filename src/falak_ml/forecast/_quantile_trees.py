# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon timeseries/models/ensemble/array_based/regressor/
# per_quantile_tabular.py. Changes: use released rows, fit weighted corrections
# to the candidate average and rearrange predictions before returning them.
"""Train a separate tree ensemble for each level of a quantile stack."""

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml.forecast import automatic


def _get_feature_df(predictions: np.ndarray, index: int) -> pd.DataFrame:
    """Flattens the observed forecast cells into one feature per candidate."""
    num_models = predictions.shape[-1]
    return pd.DataFrame(
        predictions[..., index, :].reshape(-1, num_models),
        columns=[f"model_{mi}" for mi in range(num_models)],
    )


def _features(points, reference):
    """Removes each series' last observed level to share fits across items."""
    return points.astype(np.longdouble) - reference[:, None, None]


def _center(points):
    """Uses the unweighted consensus at each quantile as the starting point."""
    count = points.shape[-1]
    return automatic.weighted_average(
        points.reshape(-1, count), np.ones(count)
    ).reshape(points.shape[:-1])


class QuantileTrees:
    """Corrects systematic errors separately at each probability level."""

    def __init__(self, levels: tuple[float, ...]):
        self._models = [
            ensemble.GradientBoostingRegressor(
                loss="quantile",
                alpha=level,
                n_estimators=32,
                max_depth=2,
                min_samples_leaf=3,
                random_state=0,
            )
            for level in levels
        ]
        self._scale = None
        self._target = None

    def fit(self, points, reference, actual, sample_weight):
        """Fits only on the released forecast cells provided by the caller."""
        features = _features(points, reference)
        errors = actual.astype(np.longdouble)[:, None] - _center(points)
        # Tree learners cast features to float32. Keep even very large
        # differences finite and give each column its own numeric range.
        self._scale = np.abs(features).max(axis=0)
        self._scale[self._scale == 0] = 1
        self._target = np.abs(errors).max(axis=0)
        self._target[self._target == 0] = 1
        inputs = (features / self._scale).astype(float)
        labels = (errors / self._target).astype(float)
        if sample_weight is not None:
            sample_weight = (sample_weight / sample_weight.max()).astype(float)
        for i, model in enumerate(self._models):
            model.fit(
                _get_feature_df(inputs, i),
                labels[:, i],
                sample_weight=sample_weight,
            )
        return self

    def predict(self, points, reference):
        """Applies learned corrections and restores nondecreasing quantiles."""
        # Beyond either training extreme every tree takes the same branch.
        features = _features(points, reference)
        bounded = np.clip(features, -self._scale, self._scale)
        inputs = (bounded / self._scale).astype(float)
        quantile_predictions = []
        for i, model in enumerate(self._models):
            forecast = model.predict(_get_feature_df(inputs, i))
            quantile_predictions.append(forecast)
        correction = np.stack(quantile_predictions, axis=-1) * self._target
        with np.errstate(over="raise", invalid="raise"):
            try:
                predictions = (_center(points) + correction).astype(float)
            except FloatingPointError as error:
                raise ValueError("Tree stack exceeds float64") from error
        return np.sort(predictions, axis=-1)
