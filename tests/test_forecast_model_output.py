# SPDX-License-Identifier: SUL-1.0
"""Say what a model returned when a forecast can't use it."""

import re

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml import forecast


class _Odd(base.RegressorMixin, base.BaseEstimator):
    """Predicts the mean, then changes it with the given function."""

    def __init__(self, change=None):
        self.change = change

    def fit(self, design, targets):
        """Remembers the average target."""
        self.n_features_in_ = design.shape[1]
        self.level_ = float(np.mean(targets))
        return self

    def predict(self, design):
        """Returns something other than one number per row."""
        return self.change(np.full(len(design), self.level_))


def _data():
    days = np.arange(40)
    rows = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=40)})
    return pd.concat(
        rows.assign(unique_id=name, y=level + np.sin(days))
        for name, level in (("north", 30), ("south", 50), ("west", 9))
    )


def _fit(model):
    return forecast.Predictor(2, metric="mae").fit(
        _data(), {"mine": model}, windows=2
    )


def _spoil(values, *pairs):
    for position, value in pairs:
        values[position] = value
    return values


@pytest.mark.parametrize(
    ("change", "found"),
    [
        (lambda values: values[:-1], "shape (2,) instead of (3,)"),
        (lambda values: values[:, None], "shape (3, 1) instead of (3,)"),
        (lambda values: values.mean(), "shape () instead of (3,)"),
        (lambda values: values.astype(str), "values of type <U32"),
        (lambda values: values * np.nan, "3 missing among 3 values"),
        (
            lambda values: _spoil(values, (0, np.nan), (2, -np.inf)),
            "1 missing and 1 infinite among 3 values",
        ),
    ],
)
def test_the_error_says_what_a_regressor_returned(change, found):
    model = forecast.regression(_Odd(change), lags=(1,), windows=())
    message = re.escape(f"finite value per ID, but _Odd returned {found}")
    with pytest.raises(ValueError, match=message):
        _fit(model)


@pytest.mark.parametrize(
    ("function", "found"),
    [
        (lambda values: values.mean(), "shape () instead of (3,)"),
        (lambda values: np.ptp(values, axis=0), "shape (5,) instead of (3,)"),
        (lambda values: values[:, 0] * np.nan, "3 missing among 3 values"),
    ],
)
def test_the_error_says_what_a_transform_returned(function, found):
    model = forecast.regression(transforms={5: function}, lags=(1,))
    message = re.escape(f"but the one for 5 values returned {found}")
    with pytest.raises(ValueError, match=message):
        _fit(model)


def _table(change):
    def model(history, future, *, freq):
        assert len(history) and freq == "D"
        return change(future[["unique_id", "ds"]].assign(prediction=1.0))

    return model


def _gap(rows):
    rows.loc[rows.index[1], "prediction"] = np.nan
    return rows


@pytest.mark.parametrize(
    ("change", "found"),
    [
        (lambda rows: None, "got None instead of a DataFrame"),
        (lambda rows: rows["prediction"], "got Series instead of a DataFrame"),
        (
            lambda rows: rows.rename(columns={"prediction": "yhat"}),
            "got a table without 'prediction'",
        ),
        (lambda rows: rows[["prediction"]], "without 'unique_id', 'ds'"),
        (
            lambda rows: rows.set_axis(["ds", "ds", "prediction"], axis=1),
            "got repeated column names",
        ),
        (lambda rows: rows.iloc[1:], "got 5 rows instead of 6"),
        (
            lambda rows: rows.assign(ds=rows["ds"].min()),
            "got two rows for 'north' at 2025-02-06 00:00:00",
        ),
        (
            lambda rows: rows.assign(ds=rows["ds"].astype(str)),
            "got a ds column of type",
        ),
        (
            lambda rows: rows.assign(prediction="1"),
            "Expected numeric predictions, got string values",
        ),
        (
            _gap,
            "grid: 1 missing among 6 values, first for 'north' at 2025-02-07",
        ),
        (
            lambda rows: rows.assign(ds=rows["ds"] + pd.Timedelta(1, "D")),
            "3 missing among 6 values, first for 'north' at 2025-02-06",
        ),
    ],
)
def test_the_error_says_what_a_function_returned(change, found):
    with pytest.raises(ValueError, match=re.escape(found)):
        _fit(_table(change))
