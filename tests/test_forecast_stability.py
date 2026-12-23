# SPDX-License-Identifier: SUL-1.0
"""Numerical stability of recursive features on nearly constant windows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast import _target_change


@pytest.mark.parametrize("size", [45, 500, 2000])
def test_straight_line_continuation(size: int) -> None:
    """A constant rolling spread must not amplify recursive rounding errors."""
    table = pd.DataFrame(
        {"ds": pd.date_range("2024-02-01", periods=size), "y": range(size)}
    )
    model = forecast.regression(
        pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge(alpha=0.01033)
        ),
        lags=(1, 2),
    )
    future = forecast.predict(table, {"ridge": model}, horizon=4)
    np.testing.assert_allclose(
        future.prediction, np.arange(size, size + 4), atol=0.2
    )


_CYCLE = 30 + 9 * np.sin(2 * np.pi * np.arange(140) / 7)


def _table(values) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=len(values))
    return pd.DataFrame({"ds": dates, "y": values})


def _scaled(model) -> pipeline.Pipeline:
    return pipeline.make_pipeline(preprocessing.StandardScaler(), model)


def _noisy(size: float) -> np.ndarray:
    return _CYCLE + np.random.default_rng(0).normal(0, size, len(_CYCLE))


@pytest.mark.parametrize("noise", [0, 1e-6, 1e-4, 1e-3])
@pytest.mark.parametrize("unit", [1e-6, 1, 1e6])
@pytest.mark.parametrize("scale", [False, True])
def test_a_clean_week_goes_on(noise, unit, scale, tmp_path) -> None:
    """The average of seven days is constant here, except for roundoff."""
    values = _noisy(noise) * unit
    predictor = forecast.Predictor(21, metric="mae").fit_single(
        _table(values[:119]), forecast.regression(scale=scale)
    )
    future = predictor.predict()
    np.testing.assert_allclose(
        future.prediction, _CYCLE[119:] * unit, atol=0.2 * unit
    )
    predictor.save(tmp_path / "week.fv", data_only=True)
    restored = forecast.Predictor.load(tmp_path / "week.fv")
    pd.testing.assert_frame_equal(restored.predict(), future)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_a_new_level_after_a_clean_week(strategy) -> None:
    """An average that never moved in training must not explode later."""
    model = forecast.fit_regression(
        _table(_CYCLE[:119]), forecast.regression(strategy=strategy), horizon=7
    )
    model.update(_table(_CYCLE + 1).iloc[119:126])
    np.testing.assert_allclose(
        model.predict().prediction, _CYCLE[126:133], atol=3
    )


def _polars(data, model):
    engine = pytest.importorskip("polars")
    model = forecast.fit_polars(
        engine.from_pandas(data),
        {"ridge": model},
        horizon=14,
        strategy="recursive",
        lags=(1, 2, 7),
        lag_transforms={1: [forecast.lag_transforms.RollingStd(7)]},
        group_lag_transforms={1: [forecast.lag_transforms.RollingMean(7)]},
        scale=True,
    )
    return model.predict()["prediction"].to_numpy()


def _quantiles(data, model):
    model = forecast.quantile_regression(
        (0.4, 0.6), strategy="recursive", estimator_factory=lambda q: model
    )
    rows = forecast.probabilistic(data, {"ridge": model}, horizon=14)
    return rows["prediction"].to_numpy()[::2]


def _weighted(data, model):
    data = data.assign(seen=1.0)
    # The average of seven days moves only on days that don't count.
    data.loc[:20, "y"] += np.linspace(5, 1, 21)
    data.loc[:27, "seen"] = 0
    model = forecast.fit_regression(
        data, forecast.regression(model), horizon=14, sample_weight="seen"
    )
    return model.predict().prediction


def _lags(data, model):
    model = forecast.lag_regression(model, rolling=(7,), expanding=True)
    return forecast.fit_regression(data, model, horizon=14).predict().prediction


def _changes(data, model):
    model = _target_change.apply(forecast.regression(model))
    return forecast.fit_regression(data, model, horizon=14).predict().prediction


@pytest.mark.parametrize(
    "path", [_polars, _quantiles, _weighted, _lags, _changes]
)
@pytest.mark.parametrize("noise", [0, 1e-6])
def test_every_scaled_model_continues_a_clean_week(path, noise) -> None:
    result = path(_table(_noisy(noise)[:119]), _scaled(linear_model.Ridge()))
    np.testing.assert_allclose(result, _CYCLE[119:133], atol=0.3)


def test_past_values_of_small_targets_still_count() -> None:
    """Sales in millions must forecast like the same sales in units."""
    level = np.random.default_rng(3).normal(size=120).cumsum()
    forecasts = []
    for unit in (1.0, 1e-6):
        data = _table(unit * (50 + level))
        model = forecast.regression(scale=False, calendar=False)
        fitted = forecast.fit_regression(data, model, horizon=5)
        forecasts.append(fitted.predict().prediction / unit)
    np.testing.assert_allclose(forecasts[1], forecasts[0], rtol=1e-9)
    assert forecasts[0].between(level[-1] + 48, level[-1] + 52).all()


def _chaos() -> pd.DataFrame:
    """Each value follows from the one before, in units of a million."""
    share = [0.3]
    while len(share) < 130:
        share.append(3.9 * share[-1] * (1 - share[-1]))
    data = _table(1e6 * np.array(share))
    data["share"] = data.y / 1e6
    data["known_at"] = data.ds - pd.Timedelta(9, "D")
    return data


def _next(value):
    """Gives the next value in the small unit."""
    return 3.9 * value / 1e6 * (1 - value / 1e6)


@pytest.mark.parametrize("known", [False, True])
def test_inputs_in_small_units_still_count(known) -> None:
    """Only past values are compared with the spread of the target."""
    data = _chaos()
    transforms = {1: lambda window: _next(window[:, 0])}
    if known:
        transforms = {1: lambda window: np.zeros(len(window))}
    model = forecast.regression(
        _scaled(linear_model.Ridge(alpha=1e-9)),
        lags=(),
        windows=(),
        ewm=(),
        transforms=transforms,
        calendar=False,
        scale=False,
    )
    names = ("share",) if known else ()
    model = forecast.fit_regression(data[:120], model, known=names)
    future = data[120:121].drop(columns="y") if known else None
    np.testing.assert_allclose(
        model.predict(future=future).prediction, data.y[120], rtol=1e-6
    )


def test_custom_polars_columns_in_small_units_still_count() -> None:
    engine = pytest.importorskip("polars")
    data = _chaos()[["ds", "y"]]
    window = forecast.PolarsWindow("next", 1, lambda past: _next(past[0]))
    for request in (window, forecast.lag_transforms.Lag(1)):
        model = forecast.fit_polars(
            engine.from_pandas(data[:120]),
            {"ridge": _scaled(linear_model.Ridge(alpha=1e-9))},
            horizon=1,
            lags=(),
            lag_transforms={1: [request]},
        )
        error = abs(model.predict()["prediction"][0] - data.y[120])
        assert (error < 1) == (request is window)


def test_counts_in_a_polars_group_still_count() -> None:
    """Sales in millions follow the number of open stores."""
    engine = pytest.importorskip("polars")
    dates = pd.date_range("2025-01-01", periods=60)
    stores = [
        pd.DataFrame({"unique_id": name, "ds": dates[start:]})
        for name, start in (("a", 0), ("b", 20), ("c", 40))
    ]
    data = pd.concat(stores, ignore_index=True)
    data["y"] = 1e6 * data.groupby("ds").unique_id.transform("count")
    model = forecast.fit_polars(
        engine.from_pandas(data),
        {"ridge": _scaled(linear_model.Ridge(alpha=1e-9))},
        horizon=1,
        lags=(),
        group_lag_transforms={1: [forecast.lag_transforms.Lag(1)]},
        time_agg="count",
    )
    result = model.predict()["prediction"].to_numpy()
    np.testing.assert_allclose(result, 3e6, rtol=0.05)
