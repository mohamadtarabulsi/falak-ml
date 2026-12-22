# SPDX-License-Identifier: SUL-1.0
"""Checks worker-side inference on series with independent dates."""

import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import ray_pooled
from tests import test_forecast_ray_pooled as pooled

pytestmark = pytest.mark.ray
_cluster = pooled._cluster  # pylint: disable=protected-access


def test_independent_live(cluster):
    """Issues on each local calendar with a separate publication delay."""
    history = pooled._frame(1)  # pylint: disable=protected-access
    history = history.sort_values("ds", ignore_index=True)
    first = history[["unique_id", "ds", "y", "available_at"]].copy()
    trained = forecast.fit_regression(
        first.iloc[:16].assign(unique_id="train"),
        forecast.regression(
            linear_model.Ridge(), strategy="direct", scale=True
        ),
        horizon=3,
    )
    second = first.assign(unique_id="02")
    second[["ds", "available_at"]] += pd.Timedelta(days=90)
    second.loc[second.index[-1], "available_at"] += pd.Timedelta(days=1)
    expected = pd.concat(
        [
            trained.transfer(first).predict().iloc[:2],
            trained.transfer(second.iloc[:-1]).predict().iloc[1:],
        ],
        ignore_index=True,
    )
    second.loc[second.index[-1], "y"] = -1e9
    refs = ray_pooled.predict_ray_ridge(
        [first, cluster.put(second)], fitted=trained, horizon=2, per_series=True
    )
    frames = pd.concat(cluster.get(refs))
    actual = pooled._sort(frames)  # pylint: disable=protected-access
    assert list(actual.bridge) == [0, 0, 1, 1]
    pd.testing.assert_series_equal(actual.ds, expected.ds)
    pd.testing.assert_series_equal(actual.prediction, expected.prediction)
