# SPDX-License-Identifier: SUL-1.0
"""Check that errors of target transforms name the series at fault."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast


def _data(value=None, count=40):
    """Three series, where the last ones hold a bad value or few rows."""
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c"], 40),
            "ds": np.tile(pd.date_range("2024-01-01", periods=40), 3),
            "y": 20 + np.random.default_rng(0).normal(size=120).cumsum(),
        }
    )
    data["y"] -= data["y"].min() - 5
    if value is not None:
        data.loc[50, "y"] = value
    first = data["ds"].max() - pd.Timedelta(count - 1, "D")
    return data[(data["unique_id"] != "b") | (data["ds"] >= first)]


def _fit(library, data, **options):
    """Fits the same recipe in either library."""
    regression = linear_model.LinearRegression()
    if library == "pandas":
        recipe = forecast.regression(
            regression, lags=(1, 2, 7), windows=(), ewm=(), calendar=False
        )
        recipe = forecast.transform(recipe, **options)
        return forecast.fit_regression(data, recipe, horizon=3)
    engine = pytest.importorskip("polars")
    if "boxcox" in options:
        options["freeze_scale"] = True
    return forecast.fit_polars(
        engine.from_pandas(data),
        {"line": regression},
        horizon=3,
        freq="D",
        lags=(1, 2, 7),
        **options,
    )


@pytest.mark.parametrize("library", ["pandas", "polars"])
@pytest.mark.parametrize(
    "option, value, message",
    [
        ("boxcox", 0, "positive targets, found 0. Affected series: 'b'"),
        ("log1p", -3, "above -1, found -3. Affected series: 'b'"),
    ],
)
def test_bad_target(library, option, value, message):
    """Name the series and the value in training rows and in updates."""
    with pytest.raises(ValueError, match=message):
        _fit(library, _data(value), **{option: True})
    data = _data()
    last = data["ds"].eq(data["ds"].max())
    model = _fit(library, data[~last], **{option: True})
    new = data[last].assign(y=[9, value, 9])
    if library == "polars":
        new = pytest.importorskip("polars").from_pandas(new)
    with pytest.raises(ValueError, match=message):
        model.update(new)


def test_short_series():
    """Say how many rows the shortest series has and how many it needs."""
    message = "3 observations, need at least 9. Affected series: 'b'"
    with pytest.raises(ValueError, match=message):
        _fit("pandas", _data(count=3), differences=(1, 7))
    message = "at least 7 observations, after any differencing. 'b' has "
    with pytest.raises(ValueError, match=message + "4"):
        _fit("pandas", _data(count=12), differences=(1, 7))
    with pytest.raises(ValueError, match=message + "3"):
        _fit("pandas", _data(count=3))
    message = "2 observations left for lag 7. Affected series: 'b'"
    with pytest.raises(ValueError, match=message):
        _fit("polars", _data(count=3), differences=(1, 7))
    with pytest.raises(ValueError, match="positive lags or 'auto'"):
        _fit("polars", _data(), differences="kpss")
