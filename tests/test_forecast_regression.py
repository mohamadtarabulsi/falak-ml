# SPDX-License-Identifier: SUL-1.0
"""Checks training labels, calendar timing and recursive feature updates."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import dummy
from sklearn import linear_model

from falak_ml.forecast.regression import regression


class _Recorder(base.RegressorMixin, base.BaseEstimator):
    """Retains exact inputs for comparison with a step-by-step reference."""

    fits = []
    calls = []

    def fit(self, design, targets):
        self.fits.append((self, design.copy(), targets.copy()))
        return self

    def predict(self, design):
        self.calls.append(design.copy())
        return design[:, 0] + 1


def _frames(values, horizon, freq="D"):
    """Builds a fully observed history and an unlabelled future panel."""
    size, count = values.shape
    dates = pd.date_range("2024-01-01", periods=count + horizon, freq=freq)
    ids = [f"id{i:02}" for i in range(size)]
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, count),
            "ds": np.tile(dates[:count], size),
            "y": values.ravel(),
        }
    )
    future = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, horizon),
            "ds": np.tile(dates[count:], size),
        }
    )
    return history, future


def _reference(past, known):
    """Builds one lag, rolling, custom, smoothing and exogenous feature row."""
    smooth = []
    for alpha in (0.25, 0.75):
        value = past[0]
        for observed in past[1:]:
            value = alpha * observed + (1 - alpha) * value
        smooth.append(value)
    return [
        past[-1],
        past[-3],
        np.mean(past[-2:]),
        np.std(past[-2:]),
        np.max(past[-4:]),
        *smooth,
        known,
    ]


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_design_matches_reference_at_every_origin(strategy):
    """No target appears in its own historical features, even after step one."""
    _Recorder.fits.clear()
    _Recorder.calls.clear()
    estimator = _Recorder()
    model = regression(
        estimator,
        strategy=strategy,
        lags=(1, 3),
        windows=(2,),
        ewm=(0.25, 0.75),
        transforms={4: lambda block: block.max(axis=1)},
        calendar=False,
        scale=False,
    )
    values = np.random.default_rng(42).normal(size=(3, 13))
    horizon = 6
    history, future = _frames(values, horizon)
    history["price"] = np.arange(len(history)) / 10
    future["price"] = np.arange(len(future)) + 100
    actual = model(history, future, freq="D")
    fits = _Recorder.fits
    assert len(fits) == (1 if strategy == "recursive" else horizon)
    assert len({id(item[0]) for item in fits}) == len(fits)
    for step, (clone, design, labels) in enumerate(fits):
        assert clone is not estimator
        expected = []
        targets = []
        for series, row in enumerate(values):
            for stop in range(4, len(row) - step):
                index = stop + step
                price = (series * len(row) + index) / 10
                expected.append(_reference(row[:stop], price))
                targets.append(row[index])
        np.testing.assert_allclose(design, expected, atol=1e-12)
        np.testing.assert_array_equal(labels, targets)

    expected = []
    for series, row in enumerate(values):
        past = list(row)
        for step in range(horizon):
            price = series * horizon + step + 100
            np.testing.assert_allclose(
                _Recorder.calls[step][series],
                _reference(past, price),
                atol=1e-12,
            )
            prediction = past[-1] + 1
            expected.append(prediction)
            if strategy == "recursive":
                past.append(prediction)
    np.testing.assert_allclose(actual.prediction, expected)


@pytest.mark.parametrize("freq", ["h", "D", "W-SUN", "MS"])
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_real_regressor_recovers_panel_trends_in_original_units(strategy, freq):
    """Two scales, a constant, shuffled rows and non-unique input indexes."""
    values = np.array([np.arange(24), 1000 + np.arange(24) * 15, np.ones(24)])
    history, future = _frames(values, 5, freq)
    history = history.sample(frac=1, random_state=0)
    future = future.sample(frac=1, random_state=2)
    future.index = np.zeros(len(future), dtype=int)
    expected = np.concatenate(
        (np.arange(24, 29), 1000 + np.arange(24, 29) * 15, np.ones(5))
    )
    estimator = linear_model.LinearRegression()
    model = regression(
        estimator,
        lags=(1, 2),
        windows=(),
        ewm=(),
        calendar=False,
        strategy=strategy,
    )
    result = model(history, future, freq=freq)
    assert not hasattr(estimator, "coef_")
    pd.testing.assert_frame_equal(
        result[["unique_id", "ds"]], future.reset_index(drop=True)
    )
    assert list(result) == ["unique_id", "ds", "prediction"]
    ordered = result.sort_values(["unique_id", "ds"])
    np.testing.assert_allclose(ordered.prediction, expected)


def test_calendar_features_use_target_hour_and_weekend():
    """Friday to Saturday crosses midnight during a leap year."""
    _Recorder.fits.clear()
    _Recorder.calls.clear()
    history, future = _frames(np.arange(120).reshape(1, -1), 13, "h")
    model = regression(_Recorder(), lags=(1,), windows=(), ewm=())
    model(history, future, freq="h")
    assert _Recorder.fits[0][1][-1, -1] == 0
    expected = np.array([0.5, 5 / 7, 5.5 / 366]) * 2 * np.pi
    np.testing.assert_allclose(
        _Recorder.calls[12][0, 1:], [*np.sin(expected), *np.cos(expected), 1]
    )


def test_transform_mutation_cannot_change_labels_or_other_series():
    """A custom function has access only to its own copy of a past window."""
    windows = []

    def span(block):
        windows.append(block.copy())
        result = np.ptp(block, axis=1)
        block.fill(12345)
        return result

    values = np.array([[1, 2, 4, 8], [10, 8, 6, 4]])
    history, future = _frames(values, 2)
    model = regression(
        dummy.DummyRegressor(),
        transforms={2: span},
        lags=(),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    result = model(history, future, freq="D")
    np.testing.assert_array_equal(history.y, values.ravel())
    np.testing.assert_array_equal(windows[0], values[:, :2])
    np.testing.assert_array_equal(windows[-1], [[8, 5.5], [4, 5.5]])
    np.testing.assert_allclose(result.prediction, 5.5)


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
def test_known_future_changes_cannot_reach_earlier_steps(strategy):
    """A promotion arriving on the final day leaves earlier forecasts alone."""
    values = np.zeros((2, 90))
    values[:, ::3] = 100
    history, future = _frames(values, 6)
    history["sale"] = history.y / 100
    future["sale"] = 0
    model = regression(strategy=strategy)
    before = model(history, future, freq="D")
    final = future.ds == future.ds.max()
    future.loc[final, "sale"] = 1
    after = model(history, future, freq="D")
    pd.testing.assert_frame_equal(before[~final], after[~final])
    assert (after[final].prediction > before[final].prediction).all()


@pytest.mark.parametrize("strategy", ["direct", "recursive"])
def test_refitting_does_not_retain_values_from_another_window(strategy):
    """Default Ridge can fit independent folds, including constant series."""
    history, future = _frames(np.tile(np.arange(15), (2, 1)), 5)
    model = regression(strategy=strategy)
    first = model(history, future, freq="D")
    constant = model(history.assign(y=53.0), future, freq="D")
    np.testing.assert_allclose(constant.prediction, 53)
    pd.testing.assert_frame_equal(first, model(history, future, freq="D"))
