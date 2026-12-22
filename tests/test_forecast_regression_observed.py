# SPDX-License-Identifier: SUL-1.0
"""Checks observed and static inputs in pooled point and quantile forecasts."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml import forecast


def _data():
    dates = pd.date_range("2025-01-01", periods=40)
    left = pd.DataFrame(
        {
            "unique_id": "first",
            "ds": dates,
            "y": np.arange(len(dates), dtype=float),
            "region": "west",
            "size": 1.0,
            "event": dates.day,
            "known_at": dates - pd.Timedelta(days=12),
            "available_at": dates + pd.Timedelta(days=1),
        }
    )
    right = left.assign(
        unique_id="second", y=left.y + 50, region="east", size=2
    )
    data = pd.concat([right, left])
    data["traffic"] = data.y + 100
    return data.sample(frac=1, random_state=33)


class _Probe(base.RegressorMixin, base.BaseEstimator):
    """Verifies that features refer to the correct origin, ID and target."""

    def fit(self, design, labels):
        lag, older, traffic, size, east, west, day = design[:, :7].T
        np.testing.assert_equal(lag, older + 2)
        np.testing.assert_equal(traffic, lag + 100)
        np.testing.assert_equal(size, 1 + (lag >= 50))
        np.testing.assert_equal(east, size == 2)
        np.testing.assert_equal(west, size == 1)
        np.testing.assert_equal(day, labels % 50 % 31 + 1)
        if design.shape[1] == 8:
            np.testing.assert_equal(labels - lag, design[:, -1])
        self.trained_ = True
        return self

    def predict(self, design):
        assert self.trained_
        traffic, size, east, west, day = design[:, 2:7].T
        np.testing.assert_equal(east, size == 2)
        np.testing.assert_equal(west, size == 1)
        return traffic + size * 10 + day


def _forecast(data, strategy, quantiles, **options):
    config = dict(
        strategy=strategy,
        lags=(1, 3),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    roles = dict(
        past=("traffic",),
        static=("size",),
        categorical=("region",),
        known=("event",),
    )
    if quantiles:
        model = forecast.quantile_regression(
            estimator_factory=lambda _: _Probe(), **config
        )
        return forecast.probabilistic(
            data, {"m": model}, horizon=(1, 3), **roles, **options
        )
    model = forecast.regression(_Probe(), **config)
    return forecast.backtest(data, {"m": model}, horizon=3, **roles, **options)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
@pytest.mark.parametrize("quantiles", [False, True])
def test_lag_date_alignment_and_frozen_observations(strategy, quantiles):
    rows = _forecast(_data(), strategy, quantiles, windows=3, max_history=20)
    size = 1 + (rows.unique_id == "second")
    lag = (rows.origin - pd.Timestamp("2025-01-01")).dt.days - 2
    lag += 50 * (size - 1)
    np.testing.assert_equal(rows.reference.to_numpy(), lag.to_numpy())
    expected = lag + 100 + size * 10 + rows.ds.dt.day
    np.testing.assert_equal(rows.prediction.to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
@pytest.mark.parametrize("quantiles", [False, True])
def test_hidden_values_and_categories_do_not_affect_forecasts(
    strategy, quantiles
):
    data = _data()
    original = _forecast(data, strategy, quantiles, windows=1)
    unpublished = data.available_at >= original.origin.min()
    data.loc[unpublished, "region"] = "other"
    data.loc[unpublished, ["y", "size", "traffic"]] = -10000
    changed = _forecast(data, strategy, quantiles, windows=1)
    pd.testing.assert_series_equal(original.prediction, changed.prediction)


@pytest.mark.parametrize(
    "role,name",
    [("past", "traffic"), ("static", "size"), ("categorical", "region")],
)
def test_each_role_works_without_other_covariates(role, name):
    model = forecast.regression()
    result = forecast.backtest(
        _data(), {"ridge": model}, horizon=3, windows=2, **{role: (name,)}
    )
    assert len(result) == 12
    assert np.isfinite(result.prediction).all()
