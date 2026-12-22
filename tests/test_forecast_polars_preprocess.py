# SPDX-License-Identifier: SUL-1.0
"""Check reusable Polars designs against the end-to-end fit path."""

from datetime import date, timedelta

import numpy as np
import pytest
from sklearn import dummy, linear_model

from falak_ml import forecast
from falak_ml.forecast import polars_design
from falak_ml.forecast.polars_preprocess import preprocess_polars

pl = pytest.importorskip("polars")


def _data():
    steps = np.r_[0:30, 5:30]
    return pl.DataFrame(
        {
            "unique_id": ["a"] * 30 + ["b"] * 25,
            "ds": steps,
            "y": steps**2,
            "volume": steps + 1,
        }
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_repeated_fits_without_rebuilding(monkeypatch, strategy):
    """Only the preparation phase may compute lag and transformation data."""
    settings = dict(
        horizon=[1, 3],
        strategy=strategy,
        freq=1,
        sample_weight="volume",
        lags=(1, 3),
        rolling=(3,),
        differences=1,
        max_history=18,
    )
    panel = _data()
    models = {
        "ridge": linear_model.Ridge(),
        "mean": dummy.DummyRegressor(),
    }
    baseline = forecast.fit_polars(panel, models, fitted=True, **settings)
    cache = preprocess_polars(panel.lazy(), **settings)
    frame = cache.to_frame()
    assert frame["ds"].min() > 12
    assert frame["ds"].max() == 29
    assert cache.sample_weight == "volume"
    assert ("horizon" in cache.feature_names) == (strategy == "stacked")
    # Inverting first differences also needs the unrequested second lead.
    expected = {1} if strategy == "recursive" else {1, 2, 3}
    assert set(frame["horizon"]) == expected
    for row in frame.iter_rows(named=True):
        assert row["ds"] == row["origin"] + row["horizon"] - 1
        assert row["y"] == 2 * row["ds"] - 1
        assert row["lag1"] == 2 * row["origin"] - 3
        assert row["volume"] == row["ds"] + 1

    def forbidden(*_, **__):
        pytest.fail("Prepared fit rebuilt the training rows")

    monkeypatch.setattr(polars_design.Design, "inputs", forbidden)
    frame.drop_in_place("y")
    for _ in range(2):
        fit = cache.fit(models, fitted=True)
        assert fit.fitted_values().equals(baseline.fitted_values())
        assert fit.predict().equals(baseline.predict())
    assert "y" in cache.to_frame().columns
    assert (
        cache.fit({"ridge": models["ridge"]})
        .predict()
        .equals(baseline.predict().filter(model="ridge"))
    )


def test_exact_calendar_release_alignment():
    """Lag rows, training targets and known values obey distinct cutoffs."""
    first = date(2024, 2, 15)
    dates = [first + timedelta(days=i) for i in range(30)]
    panel = pl.DataFrame(
        {
            "ds": dates,
            "y": range(30),
            "available_at": [d + timedelta(days=1) for d in dates],
            "discount": range(30),
            "known_at": [d - timedelta(days=2) for d in dates],
        }
    )
    cache = preprocess_polars(
        panel,
        lags=[2],
        horizon=2,
        known=["discount"],
    )
    assert cache.sample_weight is None
    assert cache.feature_names == ("lag2", "discount")
    frame = cache.to_frame()
    assert frame["ds"].max().date() == dates[-2]
    assert set(frame["horizon"]) == {1, 2}
    for row in frame.iter_rows(named=True):
        assert row["discount"] == row["y"]
        assert row["y"] == (row["ds"].date() - first).days
        assert row["lag2"] == (row["origin"].date() - first).days - 2


def test_masked_features():
    """Later leads receive no unissued future covariates."""
    panel = _data().with_columns(
        discount=pl.col("ds") + 1,
        known_at=pl.col("ds") - 1,
    )
    cache = preprocess_polars(
        panel,
        freq=1,
        lags=[1],
        horizon=2,
        known=["discount"],
        known_by_horizon={1: ["discount"], 2: []},
    )
    rows = cache.to_frame()
    assert rows.filter(horizon=1)["discount"].min() > 0
    assert rows.filter(horizon=2)["discount"].max() == 0


def test_callbacks_after_preparation():
    """Predictions on original units remain isolated across calls."""
    cache = preprocess_polars(
        _data(), freq=1, lags=[1], horizon=2, log1p=True, scale=True
    )
    model = cache.fit()
    baseline = model.predict()
    seen = []

    def before(rows):
        seen.append(rows["horizon"][0])
        return rows

    updated = model.predict(
        before_predict=before,
        after_predict=lambda rows: rows.with_columns(pl.col("prediction") + 10),
    )
    np.testing.assert_allclose(
        updated["prediction"], baseline["prediction"] + 10
    )
    assert seen == [1, 2]
    assert model.predict().equals(baseline)
    with pytest.raises(ValueError, match="fitted"):
        cache.fit(fitted="yes")
    with pytest.raises(ValueError, match="models"):
        cache.fit({})
    with pytest.raises(ValueError, match="fit_kwargs"):
        cache.fit(fit_kwargs={"unknown": {}})


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_on_demand_fitted_values(strategy, monkeypatch):
    """Diagnostics reuse the original fit, including its target scale."""
    settings = dict(
        horizon=[1, 3],
        strategy=strategy,
        freq=1,
        sample_weight="volume",
        lags=(1, 3),
        rolling=(3,),
        differences=1,
        max_history=18,
    )
    cache = preprocess_polars(_data().lazy(), **settings)
    models = {"ridge": linear_model.Ridge(), "mean": dummy.DummyRegressor()}
    expected = cache.fit(models, fitted=True, keep_last_n=8).fitted_values()
    model = cache.fit(models, keep_last_n=8)
    other = preprocess_polars(_data(), **settings).fit(models)

    def forbidden(*_, **__):
        pytest.fail("Replayed diagnostics refitted an estimator")

    monkeypatch.setattr(linear_model.Ridge, "fit", forbidden)
    with pytest.raises(ValueError, match="fitted=True"):
        model.fitted_values()
    assert cache.fitted_values(model).equals(expected)
    with pytest.raises(ValueError, match="this preparation"):
        cache.fitted_values(other)
    with pytest.raises(ValueError, match="this preparation"):
        cache.fitted_values(model.subset(["b"]))
