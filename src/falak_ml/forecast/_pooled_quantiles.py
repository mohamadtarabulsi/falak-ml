# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon timeseries/models/ensemble/array_based/regressor/
# tabular.py. Changes: pool released cells, omit the duplicate median, rescale
# each row and restore levels after fitting separate histogram regressors.
"""Learn quantiles from the full forecast distribution of every candidate."""

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml.forecast import _processors


def _get_feature_df(predictions: np.ndarray, levels: tuple) -> pd.DataFrame:
    """Flattens the quantile grid once, in level-major, then model order."""
    num_models = predictions.shape[-1]
    num_tabular_items = len(predictions)
    # The median proxy for a separate point forecast is already on this grid.
    features_array = predictions.reshape(num_tabular_items, -1)
    feature_names = []
    for quantile in levels:
        for mi in range(num_models):
            feature_names.append(f"model_{mi}_q{quantile}")
    return pd.DataFrame(features_array, columns=feature_names)


def _features(points, reference, levels):
    """Scales each forecast without consulting any other row or label."""
    changes = points.astype(np.longdouble) - reference[:, None, None]
    scale = np.abs(changes).max(axis=(1, 2))
    scale[scale == 0] = 1
    normalized = (changes / scale[:, None, None]).astype(float)
    return _get_feature_df(normalized, levels), scale


class PooledQuantiles:
    """Uses all levels to estimate each quantile of the normalized change."""

    def __init__(self, levels: tuple[float, ...]):
        self._levels = levels
        self._models = [
            ensemble.HistGradientBoostingRegressor(
                loss="quantile",
                quantile=level,
                max_iter=64,
                max_leaf_nodes=15,
                early_stopping=False,
                random_state=42,
            )
            for level in levels
        ]
        self._target_scale = None

    def fit(self, points, reference, actual, sample_weight):
        """Fits a weighted loss on outcomes released by this forecast date."""
        inputs, scale = _features(points, reference, self._levels)
        changes = (actual.astype(np.longdouble) - reference) / scale
        self._target_scale = np.max(np.abs(changes)) or 1
        labels = (changes / self._target_scale).astype(float)
        if sample_weight is not None:
            sample_weight = (sample_weight / sample_weight.max()).astype(float)
        for model in self._models:
            model.fit(inputs, labels, sample_weight=sample_weight)
        return self

    def predict(self, points, reference):
        """Restores each original scale and rearranges any crossed estimates."""
        inputs, scale = _features(points, reference, self._levels)
        with _processors.predicting(self._models[0], inputs.size):
            predictions = np.stack(
                [model.predict(inputs) for model in self._models], axis=-1
            )
        changes = predictions * (scale * self._target_scale)[:, None]
        with np.errstate(over="raise", invalid="raise"):
            try:
                values = (reference[:, None] + changes).astype(float)
            except FloatingPointError as error:
                raise ValueError("Pooled stack exceeds float64") from error
        return np.sort(values, axis=-1)
