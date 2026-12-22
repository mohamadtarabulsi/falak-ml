# SPDX-License-Identifier: SUL-1.0
"""Checks shared blocks with shifted output dates and delayed publication."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base, linear_model

from falak_ml.forecast.covariate_lags import covariate_regression
from falak_ml.forecast.portable_lags import lag_options


class _Probe(base.RegressorMixin, base.BaseEstimator):
    """Observes the examples supplied to each independent lead estimator."""

    fits = []
    queries = []

    def fit(self, design, target):
        """Stores the design matrix and labels."""
        self.fits.append((design.copy(), target.copy()))
        return self

    def predict(self, design):
        """Identifies each series by its first price."""
        self.queries.append(design.copy())
        return design[:, 2]


@pytest.fixture(name="probe")
def _probe():
    """Resets the observations across tests and cloned estimators."""
    _Probe.fits.clear()
    _Probe.queries.clear()
    return _Probe()


@pytest.fixture(name="table")
def _table():
    """Provides a delayed target and a price announced five days ahead."""
    dates = pd.date_range("2022-01-01", periods=84)
    return pd.DataFrame(
        {
            "unique_id": "A",
            "ds": dates,
            "y": np.arange(84),
            "available_at": dates.shift(1),
            "price": np.arange(84) + 100,
            "price_known_at": dates.shift(-5),
            "stock": np.arange(84) + 200,
        }
    )


def _model(data, probe):
    return covariate_regression(
        data,
        lags=[1],
        past_lags={"stock": [-1]},
        future_lags={"price": [0]},
        estimator=probe,
    )


def test_shared_ols_agrees_with_reference(table):
    """Matches both Darts 0.48.1 LinearRegressionModel shifted leads."""
    rng = np.random.default_rng(767)
    for column in ("y", "price", "rain_1", "rain_2", "stock"):
        table[column] = rng.normal(size=len(table))
    targets = table[["ds", "unique_id", "y"]]
    model = covariate_regression(
        table,
        estimator=linear_model.LinearRegression(),
        **lag_options(
            [-1, -7],
            past=["stock"],
            future=["price"],
            lags_past_covariates=3,
            lags_future_covariates=(1, 2),
        ),
    )
    actual = model.predict(targets.iloc[:80], horizon=2, output_chunk_shift=2)
    scored = model.backtest(targets, horizon=2, output_chunk_shift=2, windows=1)
    for output in (actual, scored):
        np.testing.assert_allclose(
            output.prediction,
            [0.11086308966529063, -0.12935615440864398],
            atol=1e-12,
            rtol=0,
        )
        assert output.origin.eq(table.ds.iloc[80]).all()
        assert output.ds.to_list() == table.ds.to_list()[82:]
        assert output.horizon.to_list() == [3, 4]
    np.testing.assert_array_equal(scored.actual, targets.y.iloc[82:])


def test_strict_shared_inputs_and_labels_with_bridge(table, probe):
    """Skips late training inputs for all leads without reading hidden y."""
    table.loc[20, "price_known_at"] = table.ds.iloc[18]
    table.loc[20, "price"] = np.nan
    table.loc[79, "y"] = 9e6
    # No input for unused anchors between the final fit and forecast.
    drivers = table.drop(index=[80, 81])
    forecast = _model(drivers, probe).predict(
        table.iloc[:80], horizon=2, output_chunk_shift=2
    )
    assert forecast.bridge.to_list() == [1, 1]
    assert forecast.horizon.to_list() == [3, 4]
    assert forecast.origin.eq(table.ds.iloc[80]).all()
    assert len(probe.fits) == len(probe.queries) == 2
    anchors = np.delete(np.arange(1, 75), 16)
    for lead, (design, labels) in enumerate(probe.fits):
        np.testing.assert_array_equal(design, anchors[:, None] + [-1, 199, 103])
        np.testing.assert_array_equal(labels, anchors + 3 + lead)
        np.testing.assert_array_equal(probe.queries[lead], [[78, 278, 182]])


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_published_at_origin_is_not_available(table, offset):
    """Every offset must be known before the original decision."""
    table.loc[82 + offset, "price_known_at"] = table.ds.iloc[80]
    model = covariate_regression(table, future_lags={"price": [offset]})
    with pytest.raises(ValueError, match="price .* strictly before"):
        model.backtest(table, horizon=2, output_chunk_shift=2, windows=1)


@pytest.mark.parametrize("shift", [0, 2])
def test_rolling_origins_recompute_each_release_gap(table, shift, probe):
    """Replays changing delays in a shuffled panel with overlapping IDs."""
    first = table.copy()
    first["available_at"] = first.ds
    first.loc[[78, 80], "available_at"] = table.available_at.iloc[[78, 80]]
    data = pd.concat(
        [first, first.assign(unique_id="A1", price=first.price + 500)]
    )
    data = data.sample(frac=1, random_state=93)
    result = _model(data, probe).backtest(
        data,
        horizon=2,
        windows=2,
        step=1,
        output_chunk_shift=shift,
        max_history=12,
    )
    assert len(result) == 8
    for index, group in result.groupby("origin"):
        start = table.ds.to_list().index(index)
        assert start in (81 - shift, 82 - shift)
        assert group.bridge.eq(start % 2).all()
        for name, predictions in group.groupby("unique_id"):
            assert (
                predictions.ds.to_list()
                == table.ds.to_list()[start + shift : start + shift + 2]
            )
            expected = start + shift + (100 if name == "A" else 600)
            assert predictions.prediction.eq(expected).all()
    assert all(len(labels) <= 2 * (12 - shift - 2) for _, labels in probe.fits)


@pytest.mark.parametrize("value", [True, 0.1, -2])
def test_invalid_shift(table, value, probe):
    """Rejects invalid shifts before dispatching estimators."""
    with pytest.raises(ValueError, match="output_chunk_shift"):
        _model(table, probe).predict(table, horizon=2, output_chunk_shift=value)


def test_invalid_windows_and_horizon(table, probe):
    """Rejects empty blocks or evaluations."""
    model = _model(table, probe)
    with pytest.raises(ValueError, match="windows"):
        model.backtest(table, horizon=2, windows=0)
    with pytest.raises(ValueError, match="horizon"):
        model.predict(table, horizon=[])
