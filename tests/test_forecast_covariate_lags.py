# SPDX-License-Identifier: SUL-1.0
"""Checks exact lagged driver selection and release times across panels."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base, linear_model

from falak_ml import forecast
from falak_ml.forecast.covariate_lags import covariate_regression


class _Capture(base.RegressorMixin, base.BaseEstimator):
    """Records pooled examples supplied to each direct model."""

    fits = []
    queries = []

    def fit(self, design, target):
        """Stores training inputs without retaining references."""
        self.fits.append((design.copy(), target.copy()))
        return self

    def predict(self, design):
        """Supplies the last target as a forecast."""
        self.queries.append(design.copy())
        return design[:, 0]


@pytest.fixture(name="record")
def _record():
    """Isolates examples for each test despite estimator cloning."""
    _Capture.fits.clear()
    _Capture.queries.clear()
    return _Capture()


def _signals(n=11, freq="D"):
    """Returns an external release schedule without series IDs."""
    dates = pd.date_range("2023-01-01", periods=n, freq=freq)
    return pd.DataFrame(
        {
            "ds": dates,
            "stock": 20 + np.arange(n),
            "price": 50 + np.arange(n),
            "stock_known_at": dates,
            "known_at": dates - pd.Timedelta(40, "D"),
        }
    )


def _target(n=9):
    return pd.DataFrame(
        {"ds": pd.date_range("2023-01-01", periods=n), "y": np.arange(n)}
    )


def _direct(source, estimator):
    return covariate_regression(
        source,
        lags=[1],
        past_lags={"stock": [-2]},
        future_lags={"price": [0, 1]},
        estimator=estimator,
    )


def test_clocks_are_separate_for_overlapping_ids_and_columns(record):
    """A release at a decision excludes only affected examples."""
    first = _signals()
    second = _signals()
    second["stock"] += 100
    second["price"] += 100
    first.loc[0, "stock_known_at"] = first.loc[2, "ds"]
    first.loc[0, "stock"] = np.nan
    second.loc[4, "known_at"] = second.loc[4, "ds"]
    second.loc[4, "price"] = np.nan
    source = pd.concat(
        [second.assign(unique_id="A1"), first.assign(unique_id="A")]
    ).sample(frac=1, random_state=4)
    targets = pd.concat(
        [
            _target().assign(unique_id="A1", y=lambda d: d.y + 100),
            _target().assign(unique_id="A"),
        ]
    )
    model = _direct(source, record)
    source.loc[:, "stock"] = 0
    result = forecast.predict(targets, {"drivers": model}, horizon=2)
    assert result["prediction"].tolist() == [8, 8, 108, 108]
    for lead, (matrix, labels) in enumerate(record.fits, 1):
        anchors = np.array([*range(3, 10 - lead), 102, *range(105, 110 - lead)])
        np.testing.assert_array_equal(labels, anchors + lead - 1)
        np.testing.assert_array_equal(
            matrix, anchors[:, None] + [-1, 18, 50, 51]
        )
        np.testing.assert_array_equal(
            record.queries[lead - 1], [[8, 27, 59, 60], [108, 127, 159, 160]]
        )


def test_delayed_target_and_historical_gap(record):
    """The final origin and every earlier decision include the same delay."""
    targets = _target()
    targets["available_at"] = targets["ds"] + pd.Timedelta(1, "D")
    targets.loc[3, "available_at"] = targets.loc[5, "ds"]
    source = _signals()
    source["known_at"] = source["ds"] - pd.Timedelta(1, "h")
    result = forecast.predict(
        targets, {"fit": _direct(source, record)}, horizon=1
    )
    assert result["bridge"].tolist() == [1]
    assert result["prediction"].tolist() == [7]
    np.testing.assert_array_equal(record.fits[0][1], [2, 3, 5, 6, 7])
    np.testing.assert_array_equal(record.fits[1][1], [3, 4, 6, 7])
    np.testing.assert_array_equal(record.queries[1], [[7, 26, 58, 59]])


def test_exact_calendar_alignment_and_unseen_target_independence():
    """A real regressor recovers the programmed relationship on both leads."""
    source = _signals(66, freq="MS")
    source["ds"] = (
        source["ds"].dt.tz_localize("UTC").dt.tz_convert("US/Eastern")
    )
    source["price"] = np.random.default_rng(32).normal(size=len(source))
    data = pd.DataFrame(
        {"ds": source["ds"][:64], "y": 2 * source["price"][:64] + 5}
    )
    models = {"drivers": _direct(source, linear_model.LinearRegression())}
    result = forecast.backtest(data, models, freq="MS", horizon=2, windows=3)
    np.testing.assert_allclose(result.prediction, result.actual, atol=1e-10)
    data.loc[62:, "y"] = -1000
    last = forecast.backtest(data, models, freq="MS", horizon=2, windows=1)
    np.testing.assert_allclose(last.prediction, result.prediction[-2:])


def test_default_estimator_past_uses_observation_date():
    source = _signals()[["ds", "stock"]]
    model = covariate_regression(source, past_lags={"stock": [-1]})
    result = forecast.predict(_target(), {"drivers": model}, horizon=2)
    assert np.isfinite(result.prediction).all()


@pytest.mark.parametrize(
    "mapping",
    [
        {"stock": []},
        {"stock": [True]},
        {"stock": [np.timedelta64(1, "D")]},
        {"stock": [1.0]},
        {"stock": [0]},
        {"stock": [1]},
        {"stock": [-1, -1]},
        {"missing": [-1]},
        {"ds": [-1]},
        {"stock_known_at": [-1]},
        {2: [-1]},
        {" ": [-1]},
        {},
    ],
)
def test_invalid_mapping(mapping):
    with pytest.raises(ValueError):
        covariate_regression(_signals(), past_lags=mapping)


def test_ambiguous_inputs():
    source = _signals()
    with pytest.raises(TypeError, match="DataFrame"):
        covariate_regression("data")
    with pytest.raises(TypeError, match="mapping"):
        covariate_regression(source, past_lags=[-1])
    with pytest.raises(ValueError, match="including ds"):
        covariate_regression(source.drop(columns="ds"))
    with pytest.raises(ValueError, match="Duplicate"):
        _direct(pd.concat([source, source]), None)
    with pytest.raises(ValueError, match="Missing price"):
        _direct(source.drop(columns="known_at"), None)
    with pytest.raises(ValueError, match="distinct"):
        covariate_regression(
            source, past_lags={"price": [-1]}, future_lags={"price": [0]}
        )


def test_missing_and_late_inputs():
    source = _signals()
    targets = _target()
    with pytest.raises(ValueError, match="Missing covariate rows"):
        forecast.predict(
            targets, {"m": _direct(source.iloc[:-1], None)}, horizon=2
        )
    source.loc[10, "known_at"] = source.loc[9, "ds"]
    with pytest.raises(ValueError, match="price at offset 1"):
        forecast.predict(targets, {"m": _direct(source, None)}, horizon=1)
    source.loc[:8, "stock_known_at"] = source.loc[9, "ds"]
    source.loc[7, "stock_known_at"] = source.loc[7, "ds"]
    source.loc[10, "known_at"] = source.loc[8, "ds"]
    with pytest.raises(ValueError, match="released training examples"):
        forecast.predict(targets, {"m": _direct(source, None)}, horizon=1)


def test_rejects_invalid_direct_calls():
    model = _direct(_signals(), None)
    history = _target().assign(unique_id="series")
    future = _signals().iloc[9:][["ds"]].assign(unique_id="series")
    with pytest.raises(ValueError, match="leave known empty"):
        model(history.assign(x=1), future.assign(x=2), freq="D")
    with pytest.raises(ValueError, match="Too little"):
        model(history.iloc[-2:], future, freq="D")
    with pytest.raises(ValueError, match="outside calendar"):
        extreme = covariate_regression(
            _signals(), future_lags={"price": [10**30]}
        )
        extreme(history, future, freq="D")
    future.attrs["forecast_origin"] = history["ds"].iloc[-1]
    with pytest.raises(ValueError, match="future grid"):
        model(history, future, freq="D")
    future.attrs.clear()
    history.attrs["forecast_releases"] = tuple([future.ds.iloc[0]] * 9)
    with pytest.raises(ValueError, match="Target must be released"):
        model(history, future, freq="D")


@pytest.mark.parametrize("delay", [0, 2])
def test_target_lags_alone_match_a_plain_loop(delay):
    """Every lead trains on the same origins, up to the last full block."""
    rng = np.random.default_rng(21)
    values = rng.normal(size=(2, 60)).cumsum(axis=1)
    dates = pd.date_range("2024-05-01", periods=60)
    data = pd.concat(
        pd.DataFrame({"unique_id": name, "ds": dates, "y": y})
        for name, y in zip("ab", values, strict=True)
    )
    lags, horizon = np.array([1, 2, 4]), 3 + delay
    model = covariate_regression(
        lags=lags.tolist(), estimator=linear_model.LinearRegression()
    )
    rows = model.predict(data, horizon=3, output_chunk_shift=delay)
    origins = np.arange(4, 60 - horizon + 1)
    design = np.concatenate([y[origins[:, None] - lags] for y in values])
    query = values[:, 60 - lags]
    expected = [
        linear_model.LinearRegression()
        .fit(design, np.concatenate([y[origins + lead] for y in values]))
        .predict(query)
        for lead in range(delay, horizon)
    ]
    np.testing.assert_allclose(
        rows["prediction"], np.transpose(expected).ravel()
    )


def test_target_lags_alone_equal_direct_regression_in_a_run():
    """In a comparison, each lead keeps its newest rows as regression does."""
    data = _signals(40)[["ds"]].assign(
        y=np.random.default_rng(8).normal(size=40).cumsum()
    )
    models = {
        "lags": covariate_regression(lags=[1, 3]),
        "direct": forecast.regression(
            strategy="direct",
            lags=[1, 3],
            windows=(),
            ewm=(),
            calendar=False,
            scale=False,
        ),
    }
    rows = forecast.backtest(data, models, horizon=3, windows=2)
    wide = rows.pivot(index="ds", columns="model", values="prediction")
    np.testing.assert_allclose(wide["lags"], wide["direct"])


def test_table_without_lags_is_not_ignored():
    with pytest.raises(ValueError, match="or leave out covariates"):
        covariate_regression(_signals(), lags=[1])
    with pytest.raises(ValueError, match="covariate names in data"):
        covariate_regression(lags=[1], past_lags={"stock": [-1]})
