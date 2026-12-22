# SPDX-License-Identifier: SUL-1.0
"""Recursive fitted values against explicit historical feedback paths."""

import numpy as np
import pytest
from sklearn import dummy, linear_model

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.polars_preprocess import preprocess_polars

pl = pytest.importorskip("polars")


def _panel(name="a"):
    return pl.DataFrame(
        {
            "unique_id": [name] * 15,
            "ds": list(range(15)),
            "y": np.arange(15) ** 2,
        }
    )


def _prepare(data, **kwargs):
    return preprocess_polars(
        data, horizon=3, strategy="recursive", freq=1, lags=(1,), **kwargs
    )


def test_recursive_feedback():
    """Check the frozen estimator predictions against hand-fed lag values."""
    table = _prepare(_panel())
    fitted = table.fit({"ridge": linear_model.Ridge()})
    replay = table.fitted_values(fitted, steps=3)
    assert replay.height == 14 + 13 + 12
    assert replay.filter(pl.col("horizon") == 1).equals(
        table.fitted_values(fitted)
    )
    ridge = fitted.estimators["ridge"][1]
    for row in replay.iter_rows(named=True):
        expected = (row["origin"] - 1) ** 2
        for _ in range(row["horizon"]):
            expected = ridge.predict([[expected]])[0]
        assert row["prediction"] == pytest.approx(expected)
        assert row["actual"] == row["ds"] ** 2


def test_differences():
    """Use only the pre-origin level when inverting a differenced path."""
    table = _prepare(_panel(), differences=1)
    fitted = table.fit(
        {"change": dummy.DummyRegressor(strategy="constant", constant=2)}
    )
    rows = table.fitted_values(fitted, steps=4)
    assert rows["horizon"].max() == 4
    np.testing.assert_allclose(
        rows["prediction"], (rows["origin"] - 1) ** 2 + 2 * rows["horizon"]
    )


def test_known_publication():
    """The issue date stays fixed and unavailable inputs stop only that ID."""
    data = pl.concat([_panel("b"), _panel()]).with_columns(
        promo=pl.col("ds") % 5,
        known_at=pl.col("ds")
        - pl.when(pl.col("unique_id") == "b").then(2).otherwise(3),
    )
    table = _prepare(data, known=("promo",))
    fitted = table.fit({"ridge": linear_model.Ridge()})
    rows = table.fitted_values(fitted, steps=5)
    assert rows.filter(pl.col("unique_id") == "b")["horizon"].max() == 2
    assert rows.filter(pl.col("unique_id") == "a")["horizon"].max() == 3
    ridge = fitted.estimators["ridge"][1]
    for row in rows.iter_rows(named=True):
        expected = (row["origin"] - 1) ** 2
        for step in range(row["origin"], row["ds"] + 1):
            expected = ridge.predict([[expected, step % 5]])[0]
        assert row["prediction"] == pytest.approx(expected)


def test_grouped_feedback():
    """Group lag rows use the complete predicted cohort in feedback."""
    data = pl.concat([_panel("b").with_columns(y=pl.col("y") + 20), _panel()])
    table = _prepare(data, group_lag_transforms={1: [lt.Lag(1)]})
    fitted = table.fit({"ridge": linear_model.Ridge()})
    rows = table.fitted_values(fitted, steps=2)
    predictions = rows.filter(pl.col("origin") == 7).sort(
        "horizon", "unique_id"
    )
    first = predictions["prediction"].to_numpy()[:2]
    features = np.column_stack([first, np.repeat(first.sum(), 2)])
    expected = fitted.estimators["ridge"][1].predict(features)
    np.testing.assert_allclose(predictions["prediction"][2:], expected)


def test_invalid_steps():
    """The optional argument applies only to recursive prediction."""
    table = preprocess_polars(_panel(), horizon=2, freq=1, lags=(1,))
    fitted = table.fit()
    with pytest.raises(ValueError, match="recursive"):
        table.fitted_values(fitted, steps=2)
    with pytest.raises(ValueError, match="steps"):
        table.fitted_values(fitted, steps=0)


def test_delayed_target():
    """A label released exactly at issue cannot feed the second forecast."""
    data = _panel().with_columns(available_at=pl.col("ds") + 1)
    table = preprocess_polars(
        data, horizon=2, strategy="recursive", freq=1, lags=(2,)
    )
    fitted = table.fit()
    replay = table.fitted_values(fitted, steps=2)
    assert replay.height > 0
    assert replay.equals(table.fitted_values(fitted))
