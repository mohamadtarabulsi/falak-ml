# SPDX-License-Identifier: SUL-1.0
"""Tests StatsForecast adapters against the upstream one-shot API."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import panel, probabilistic
from falak_ml.forecast import statsforecast_models as sf


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2026-01-01", periods=68)
    values = 10.5 + np.sin(np.arange(64) * 1.57)
    noise = np.random.default_rng(2026).normal(0, 0.1, size=64)
    data = pd.DataFrame(
        {"unique_id": "A", "ds": dates[:64], "y": values + noise}
    )
    future = pd.DataFrame({"unique_id": "A", "ds": dates[64:]})
    return data, future


@pytest.mark.parametrize("name", ["AutoTBATS", "TBATS"])
def test_tbats_reference(name: str) -> None:
    models = pytest.importorskip("statsforecast.models")
    estimator = getattr(models, name)(
        season_length=[4],
        use_boxcox=False,
        use_arma_errors=False,
        use_trend=None if name == "AutoTBATS" else False,
        use_damped_trend=False,
    )
    history, future = _frames()
    reference = estimator.forecast(
        y=history.y.to_numpy(copy=True), h=4, level=[0, 80, 95]
    )
    point = sf.statsforecast_model(estimator)
    actual = point(history, future, freq="D")
    pd.testing.assert_frame_equal(actual.drop(columns="prediction"), future)
    np.testing.assert_allclose(actual.prediction, reference["mean"])
    levels = (0.9, 0.025, 0.5, 0.1)
    bands = sf.statsforecast_quantiles(estimator, quantiles=levels)
    rows = bands(history, future, freq="D")
    np.testing.assert_array_equal(rows["quantile"], np.tile(levels, 4))
    for q, key in zip(levels, ("hi-80", "lo-95", "lo-0", "lo-80"), strict=True):
        np.testing.assert_allclose(
            rows.loc[rows["quantile"] == q, "prediction"], reference[key]
        )


def test_arima_known_features_by_series_and_time() -> None:
    models = pytest.importorskip("statsforecast.models")
    history, future = _frames()
    data = pd.concat([history, future], ignore_index=True)
    data["time"] = np.arange(68, dtype=float)
    data["event"] = (data["time"] % 2).astype(float)
    data["y"] += 1.5 * data.time - 0.5 * data.event
    data = pd.concat([data, data.assign(unique_id="B", y=40 - data.y)])
    history = data[data.y.notna()].sample(frac=1, random_state=1)
    future = data[data.y.isna()][["unique_id", "ds", "event", "time"]].sample(
        frac=1, random_state=2
    )
    model = models.ARIMA(order=(0, 0, 0))
    point = sf.statsforecast_model(model, covariates=True)
    bands = sf.statsforecast_quantiles(model, covariates=True)
    actual = point(history, future, freq="D")
    intervals = bands(history, future, freq="D")
    pd.testing.assert_frame_equal(
        actual[["unique_id", "ds"]],
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    for series, rows in data.groupby("unique_id"):
        matrix = rows[["time", "event"]].to_numpy(copy=True)
        reference = model.forecast(
            y=rows.y.iloc[:64].to_numpy(copy=True),
            h=4,
            level=[80],
            X=matrix[:64],
            X_future=matrix[64:],
        )
        selected = actual[actual.unique_id == series].sort_values("ds")
        np.testing.assert_allclose(selected.prediction, reference["mean"])
        lower = intervals[
            (intervals.unique_id == series) & (intervals["quantile"] == 0.1)
        ].sort_values("ds")
        np.testing.assert_allclose(lower.prediction, reference["lo-80"])


def test_delayed_releases_do_not_leak_into_native_intervals() -> None:
    models = pytest.importorskip("statsforecast.models")
    data, future = _frames()
    data["available_at"] = pd.date_range("2026-01-03", periods=len(data))
    model = models.Naive()
    forecasters = {"naive": sf.statsforecast_quantiles(model)}
    original = probabilistic(data, forecasters, horizon=2)
    data.loc[data.index[-2:], "y"] += 1000
    revised = probabilistic(data, forecasters, horizon=2)
    pd.testing.assert_frame_equal(original, revised)
    assert set(original.ds) == set(future.ds.iloc[:2])
    direct = model.forecast(
        y=data.y.iloc[:-2].to_numpy(copy=True), h=4, level=[80]
    )
    upper = original[original["quantile"] == 0.9].sort_values("ds")
    np.testing.assert_allclose(upper.prediction, direct["hi-80"][-2:])


def test_conformal_intervals_include_release_gap() -> None:
    models = pytest.importorskip("statsforecast.models")
    utils = pytest.importorskip("statsforecast.utils")
    data, _ = _frames()
    data["available_at"] = pd.date_range("2026-01-03", periods=len(data))
    prepared = panel.prepare(data)
    history, grid = prepared.window(prepared.next_date, 2)
    assert len(grid) == 4
    wrong = models.CrostonSBA(
        prediction_intervals=utils.ConformalIntervals(h=2)
    )
    with pytest.raises(ValueError, match="publication gap"):
        sf.statsforecast_quantiles(wrong)(history, grid, freq="D")
    model = models.CrostonSBA(
        prediction_intervals=utils.ConformalIntervals(h=4)
    )
    actual = sf.statsforecast_quantiles(model)(history, grid, freq="D")
    reference = model.forecast(y=history.y.to_numpy(copy=True), h=4, level=[80])
    np.testing.assert_allclose(
        actual.loc[actual["quantile"] == 0.1, "prediction"], reference["lo-80"]
    )


def test_rejects_late_features_and_unsupported_models() -> None:
    models = pytest.importorskip("statsforecast.models")
    with pytest.raises(ValueError, match="exogenous"):
        sf.statsforecast_model(models.TBATS(season_length=7), covariates=True)
    history, future = _frames()
    bands = sf.statsforecast_quantiles(models.ARIMA(), covariates=True)
    with pytest.raises(ValueError, match="known covariate"):
        bands(history, future, freq="D")
    data = pd.concat([history, future], ignore_index=True)
    data["price"] = 1.5
    data["known_at"] = history.ds.min()
    data.loc[data.index[-1], "known_at"] = future.ds.min()
    with pytest.raises(ValueError, match="known_at"):
        probabilistic(data, {"bands": bands}, horizon=4, known=("price",))


def test_model_snapshot_and_fresh_series_fits() -> None:
    class Counter:
        def __init__(self):
            self.calls = 0

        def forecast(self, *, y, h):
            self.calls += 1
            y[:] = self.calls
            return {"mean": y[:h]}

    history, future = _frames()
    history = pd.concat([history, history.assign(unique_id="B")])
    future = pd.concat([future, future.assign(unique_id="B")])
    original = history.copy()
    estimator = Counter()
    point = sf.statsforecast_model(estimator)
    estimator.calls = 12
    for _ in range(2):
        assert (point(history, future, freq="D").prediction == 1).all()
    assert estimator.calls == 12
    pd.testing.assert_frame_equal(history, original)


def test_input_guards() -> None:
    with pytest.raises(TypeError, match="instance"):
        sf.statsforecast_model(SimpleNamespace)
    model = SimpleNamespace(forecast=lambda **kwargs: None)
    with pytest.raises(TypeError, match="boolean"):
        sf.statsforecast_model(model, covariates=1)
    with pytest.raises(ValueError, match="Provide quantiles"):
        sf.statsforecast_quantiles(model, quantiles=None)
    with pytest.raises(ValueError, match="whole-percent"):
        sf.statsforecast_quantiles(model, quantiles=(0.127,))
    history, future = _frames()
    point = sf.statsforecast_model(model)
    with pytest.raises(ValueError, match="history"):
        point(history, future.assign(y=0), freq="D")
    with pytest.raises(ValueError, match="regular time grid"):
        point(history, future.iloc[1:], freq="D")
    with pytest.raises(ValueError, match="dictionary"):
        point(history, future, freq="D")


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ({"mean": np.ones(4)}, "lo-80"),
        ({"lo-80": np.zeros(3)}, "finite"),
        ({"lo-80": np.full(4, np.inf)}, "finite"),
        ({"lo-80": np.ones(4), "hi-80": np.zeros(4)}, "nondecreasing"),
        ({"lo-0": np.zeros(4), "hi-0": np.ones(4)}, "median"),
    ],
)
def test_rejects_invalid_intervals(output, message) -> None:
    model = SimpleNamespace(forecast=lambda **kwargs: output)
    quantiles = (0.5,) if "lo-0" in output else (0.1,)
    bands = sf.statsforecast_quantiles(model, quantiles=quantiles)
    history, future = _frames()
    with pytest.raises(ValueError, match=message):
        bands(history, future, freq="D")
