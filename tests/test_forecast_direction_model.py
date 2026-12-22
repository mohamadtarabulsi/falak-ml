# SPDX-License-Identifier: SUL-1.0
"""Check directional classifications, training cutoffs and implied levels."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import dummy
from sklearn import linear_model

from falak_ml.forecast import direction_model
from falak_ml.forecast import run


def _panels(values, horizon=2):
    targets = np.atleast_2d(values)
    size, count = targets.shape
    dates = pd.date_range("2024-01-01", periods=count + horizon)
    names = ["a", "b", "c"][:size]
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(names, count),
            "ds": np.tile(dates[:count], size),
            "y": targets.ravel(),
        }
    )
    future = pd.DataFrame(
        {
            "unique_id": np.repeat(names, horizon),
            "ds": np.tile(dates[count:], size),
        }
    )
    return history, future


class _Recorder(base.ClassifierMixin, base.BaseEstimator):
    """Records arrays across clones instead of fitting a decision boundary."""

    fits = []
    calls = []

    def __init__(self, answer=(1, -1)):
        self.answer = answer

    def fit(self, design, labels):
        self.fits.append((self, design.copy(), labels.copy()))
        return self

    def predict(self, design):
        self.calls.append(design.copy())
        return np.asarray(self.answer)


def test_per_lead_design_labels_and_history_only_medians():
    values = np.array([[2, 8, 5, 4, 1, 4, 6], [7, 9, 5, 3, 8, 6, 7]])
    history, future = _panels(values)
    history["feature"] = np.tile(np.arange(7), 2)
    future["feature"] = [7, 8, 7, 8]
    classifier = _Recorder()
    classifier.fits.clear()
    classifier.calls.clear()
    model = direction_model(
        classifier, lags=(1, 3), windows=(2,), calendar=False
    )
    result = model(history.iloc[::-1], future.iloc[::-1], freq="D")
    pd.testing.assert_frame_equal(
        result[["unique_id", "ds"]],
        future[["unique_id", "ds"]].iloc[::-1].reset_index(drop=True),
    )
    assert len(classifier.fits) == len(classifier.calls) == 2
    assert classifier.fits[0][0] is not classifier.fits[1][0]
    expected = []
    for lead in (1, 2):
        fitted, design, labels = classifier.fits[lead - 1]
        assert fitted is not classifier
        rows = []
        signs = []
        current = []
        for series, direction in zip(values, classifier.answer, strict=True):
            changes = series[lead:] - series[:-lead]
            estimate = np.median(changes[np.sign(changes) == direction])
            expected.append(series[-1] + estimate)
            for step in [*range(2, 7 - lead), 6]:
                recent = series[step - 1 : step + 1]
                row = [
                    series[step],
                    series[step - 2],
                    recent.mean(),
                    recent.std(),
                    step + lead,
                ]
                if step == 6:
                    current.append(row)
                else:
                    rows.append(row)
                    signs.append(np.sign(series[step + lead] - series[step]))
        np.testing.assert_allclose(design, rows)
        np.testing.assert_array_equal(labels, signs)
        np.testing.assert_allclose(classifier.calls[lead - 1], current)
    np.testing.assert_allclose(
        result.prediction, np.array(expected).reshape(2, 2).T.ravel()[::-1]
    )


@pytest.mark.parametrize("slope", [0, -2, 3])
def test_single_class_needs_no_fit(slope):
    history, future = _panels(np.arange(9) * slope)
    model = direction_model(linear_model.LogisticRegression())
    points = model(history, future, freq="D")
    np.testing.assert_array_equal(points.prediction, np.array([9, 10]) * slope)


def test_pooled_sign_never_observed_locally_means_flat():
    history, future = _panels([np.arange(10) * 2, -np.arange(10), np.ones(10)])
    model = direction_model(
        dummy.DummyClassifier(strategy="constant", constant=1)
    )
    points = model(history, future, freq="D")
    np.testing.assert_array_equal(points.prediction, [20, 22, -9, -9, 1, 1])


def test_default_forest_learns_alternating_levels():
    history, future = _panels([10, 20] * 20, horizon=4)
    model = direction_model(calendar=False)
    points = model(history, future, freq="D")
    np.testing.assert_array_equal(points.prediction, [10, 20, 10, 20])
    pd.testing.assert_frame_equal(points, model(history, future, freq="D"))


def test_run_does_not_see_unreleased_observations():
    data, _ = _panels(np.arange(20))
    data["available_at"] = data.ds + pd.Timedelta(1, unit="D")
    data.loc[19, "y"] = -1000
    result = run(
        data,
        {"direction": direction_model()},
        windows=2,
        horizon=2,
        step=1,
        ensemble=False,
        select=False,
    )
    assert (result.backtest.bridge == 1).all()
    np.testing.assert_array_equal(result.future.prediction, [20, 21])
    days = (result.backtest.ds - data.ds.iloc[0]).dt.days
    np.testing.assert_array_equal(result.backtest.prediction, days)


@pytest.mark.parametrize(
    "answer", [(2,), (np.nan,), ("1",), (0, 1), ((0, 1),), (True,)]
)
def test_reject_invalid_predicted_classes(answer):
    history, future = _panels([1, 2, 1, 4, 3], horizon=1)
    model = direction_model(_Recorder(answer), lags=(1,), windows=())
    with pytest.raises(ValueError, match="Classifier must predict"):
        model(history, future, freq="D")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"estimator": linear_model.Ridge()}, "classifier"),
        ({"estimator": 1}, "classifier"),
        ({"lags": (), "windows": ()}, "at least one lag"),
        ({"lags": (True,)}, "positive integer"),
        ({"windows": (0,)}, "positive integer"),
    ],
)
def test_reject_invalid_options(options, message):
    with pytest.raises(ValueError, match=message):
        direction_model(**options)


def test_invalid_calendar_flag():
    with pytest.raises(TypeError, match="calendar"):
        direction_model(calendar=1)


def test_insufficient_history_for_longest_lead():
    history, future = _panels(np.arange(8))
    with pytest.raises(ValueError, match="at least 9"):
        direction_model()(history, future, freq="D")


def test_unrepresentable_change():
    history, future = _panels([1e308, -1e308], horizon=1)
    model = direction_model(lags=(1,), windows=())
    with pytest.raises(ValueError, match="numeric range"):
        model(history, future, freq="D")


def test_late_labels_and_known_inputs_drop_only_unavailable_rows():
    history, future = _panels([2, 9, 4, 3, 8, 1, 5])
    history["price"] = np.arange(7)
    future["price"] = [7, 8]
    dates = history.ds
    releases = dates.copy()
    # The second target blocks two consecutive historical origins.
    releases.iloc[1] = dates.iloc[3]
    known_at = [dates.iloc[0]] * 7
    # This price is released in time for lead one, but not lead two.
    known_at[5] = dates.iloc[4]
    history = history.iloc[::-1]
    history.attrs["forecast_releases"] = tuple(releases[::-1])
    history.attrs["forecast_known_at"] = tuple(known_at[::-1])
    classifier = _Recorder((1,))
    classifier.fits.clear()
    model = direction_model(classifier, lags=(1,), windows=(), calendar=False)
    model(history, future, freq="D")
    assert len(classifier.fits) == 2
    first, second = classifier.fits[0], classifier.fits[1]
    np.testing.assert_array_equal(first[1], [[2, 1], [3, 4], [8, 5], [1, 6]])
    np.testing.assert_array_equal(first[2], [1, 1, -1, 1])
    np.testing.assert_array_equal(second[1], [[2, 2], [8, 6]])
    np.testing.assert_array_equal(second[2], [1, -1])


def test_reject_lead_without_a_released_training_row():
    history, future = _panels([2, 9, 4, 3, 8, 1, 5])
    history["price"] = np.arange(7)
    future["price"] = [7, 8]
    history.attrs["forecast_known_at"] = tuple(
        history.ds - pd.Timedelta(1, "D")
    )
    model = direction_model(lags=(1,), windows=())
    with pytest.raises(ValueError, match="released.*lead 2"):
        model(history, future, freq="D")
