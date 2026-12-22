# SPDX-License-Identifier: SUL-1.0
"""Checks state-space forecasts and joint paths against references."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import special

from falak_ml import forecast
from falak_ml.forecast import state_space as ss


def _frames(*, integrate: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-03-01", periods=116)
    known = rng.normal(size=116)
    values = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=110)
    values += known[:110, None] * np.array([5, 2])
    if integrate:
        values = np.cumsum(values, axis=0)
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(["A", "B"], 110),
            "ds": np.tile(dates[:110], 2),
            "x": np.tile(known[:110], 2),
            "y": values.T.ravel(),
        }
    )
    future = pd.DataFrame(
        {
            "unique_id": np.repeat(["A", "B"], 6),
            "ds": np.tile(dates[110:], 2),
            "x": np.tile(known[110:], 2),
        }
    )
    return history, future


def test_seasonal_estimates_with_local_features_and_shuffled_rows() -> None:
    backend = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    history, future = _frames()
    future.loc[future.unique_id == "B", "x"] += 2
    future = future.sample(frac=1, random_state=12)
    model = ss.sarimax((0, 0, 0), seasonal_order=(1, 0, 0, 4), covariates=True)
    rows = model(history.sample(frac=1, random_state=1), future, freq="D")
    pd.testing.assert_frame_equal(
        rows.drop(columns="prediction"),
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    for name, data in history.groupby("unique_id"):
        result = backend.SARIMAX(
            data.y.to_numpy(),
            order=(0, 0, 0),
            seasonal_order=(1, 0, 0, 4),
            trend="c",
            exog=data[["x"]].to_numpy(),
        ).fit(disp=False, maxiter=100)
        expected = result.forecast(
            steps=6,
            exog=future[future.unique_id == name]
            .sort_values("ds")[["x"]]
            .to_numpy(),
        )
        observed = rows[rows.unique_id == name].sort_values("ds")
        np.testing.assert_allclose(observed.prediction, expected)


@pytest.mark.parametrize("difference", [0, 1])
def test_joint_mean_and_marginal_variance(difference: int) -> None:
    backend = pytest.importorskip("statsmodels.tsa.statespace.varmax")
    data, future = _frames(integrate=bool(difference))
    model = ss.varmax(covariates=True, difference=difference)
    levels = (0.975, 0.5, 0.025)
    predict = ss.state_space_quantiles(model, quantiles=levels)
    rows = predict(data, future, freq="D")
    np.testing.assert_array_equal(rows["quantile"], np.tile(levels, 12))
    y = data.y.to_numpy().reshape(2, -1).T
    x = data.x.to_numpy()[difference:110, None]
    fit = backend.VARMAX(
        np.diff(y, n=difference, axis=0),
        order=(1, 0),
        exog=x,
        trend="c",
    ).fit(disp=False, maxiter=100)
    reference = fit.get_forecast(steps=6, exog=future.x.to_numpy()[:6, None])
    mean = reference.predicted_mean
    if difference:
        mean = y[-1] + mean.cumsum(axis=0)
    # The VAR(1) response to a shock i steps earlier is A**i. A forecast
    # of levels sums these response matrices when the fit uses increments.
    transition = fit.coefficient_matrices_var[0]
    covariance = fit.filter_results.state_cov[:, :, 0]
    impulses = np.stack(
        [np.linalg.matrix_power(transition, i) for i in range(6)]
    )
    if difference:
        impulses = impulses.cumsum(axis=0)
    variance = (impulses @ covariance @ impulses.transpose(0, 2, 1)).cumsum(
        axis=0
    )
    errors = np.sqrt(variance.diagonal(axis1=1, axis2=2))
    for level in levels:
        observed = rows[rows["quantile"] == level]
        expected = mean + special.ndtri(level) * errors
        np.testing.assert_allclose(
            observed.prediction, expected.T.ravel(), atol=1e-6
        )


def test_integrated_paths_reproduce_dependence_and_mean() -> None:
    pytest.importorskip("statsmodels")
    data, future = _frames(integrate=True)
    point = ss.varmax(difference=1, covariates=True)
    predict = ss.state_space_samples(point, num_samples=400, seed=17)
    paths = predict(data, future, freq="D")
    pd.testing.assert_frame_equal(paths, predict(data, future, freq="D"))
    values = paths.prediction.to_numpy().reshape(2, 6, -1)
    mean = point(data, future, freq="D").prediction.to_numpy().reshape(2, 6)
    np.testing.assert_allclose(values.mean(axis=2), mean, atol=0.4)
    assert np.corrcoef(values[:, 0])[0, 1] > 0.5
    assert np.corrcoef(values[0, :2])[0, 1] > 0.5


def test_local_streams_are_independent() -> None:
    pytest.importorskip("statsmodels")
    data, future = _frames()
    data["y"] = np.tile(data.y.iloc[:110], 2)
    model = ss.state_space_samples(ss.sarimax(), num_samples=20)
    rows = model(data, future, freq="D")
    values = rows.prediction.to_numpy().reshape(2, -1)
    assert not np.array_equal(values[0], values[1])


def test_delayed_values_do_not_affect_forecasts() -> None:
    backend = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    history, _ = _frames(integrate=True)
    data = history.iloc[:110].drop(columns="x")
    data["available_at"] = data.ds + pd.Timedelta(days=2)
    point = ss.sarimax(order=(0, 1, 0), trend="n")
    models = {"walk": ss.state_space_quantiles(point)}
    rows = forecast.probabilistic(data, models, horizon=2)
    data.loc[data.index[-2:], "y"] += 1e6
    revised = forecast.probabilistic(data, models, horizon=2)
    pd.testing.assert_frame_equal(rows, revised)
    result = backend.SARIMAX(
        data.y.iloc[:-2].to_numpy(), order=(0, 1, 0), trend="n"
    ).fit(disp=False)
    reference = result.get_forecast(steps=4).conf_int(alpha=0.1)
    high = rows[rows["quantile"] == 0.95].sort_values("ds")
    np.testing.assert_allclose(high.prediction, reference[-2:, 1])


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ss.varmax((1, 1)),
        lambda: ss.varmax((0, 0)),
        lambda: ss.varmax(difference=2),
        lambda: ss.sarimax((0, True, 1)),
        lambda: ss.sarimax((1, -1, 1)),
        lambda: ss.sarimax((0, 1)),
        lambda: ss.sarimax(seasonal_order=(1, 0, 0, 0)),
        lambda: ss.sarimax(trend="z"),
        lambda: ss.varmax(maxiter=0),
        lambda: ss.state_space_samples(ss.sarimax(), num_samples=0),
        lambda: ss.state_space_samples(ss.sarimax(), seed=-1),
        lambda: ss.state_space_quantiles(ss.sarimax(), quantiles=None),
        lambda: ss.state_space_quantiles(ss.sarimax(), quantiles=[0.5, 0.5]),
    ],
)
def test_invalid_options(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_requires_point_forecaster() -> None:
    with pytest.raises(TypeError, match="boolean"):
        ss.sarimax(covariates="yes")
    with pytest.raises(TypeError, match="point"):
        ss.state_space_samples(ss.state_space_quantiles(ss.sarimax()))


def test_reject_invalid_panels() -> None:
    data, future = _frames()
    with pytest.raises(ValueError, match="two series"):
        ss.varmax()(data.iloc[:110], future.iloc[:6], freq="D")
    with pytest.raises(ValueError, match="known covariate"):
        ss.sarimax(covariates=True)(
            data.drop(columns="x"), future.drop(columns="x"), freq="D"
        )
    with pytest.raises(ValueError, match="Insufficient"):
        ss.sarimax((115, 0, 0))(data, future, freq="D")
    with pytest.raises(ValueError, match="collinear"):
        ss.varmax()(data.assign(y=data.x), future, freq="D")
    future.loc[0, "x"] += 10
    with pytest.raises(ValueError, match="shared"):
        ss.varmax(covariates=True)(data, future, freq="D")


def test_missing_backend(monkeypatch) -> None:
    data, future = _frames()
    monkeypatch.setitem(sys.modules, "statsmodels.tsa.statespace.sarimax", None)
    with pytest.raises(ImportError, match=r"falak-ml\[diagnostics\]"):
        ss.sarimax()(data, future, freq="D")


def test_broken_optimization_and_invalid_forecasts(monkeypatch) -> None:
    backend = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    data, future = _frames()
    result = SimpleNamespace(
        mle_retvals={"converged": False},
        params=np.ones(2),
        simulate=lambda **_: np.array([np.inf]),
    )
    monkeypatch.setattr(backend.SARIMAX, "fit", lambda *_, **__: result)
    model = ss.state_space_samples(ss.sarimax())
    with pytest.raises(ValueError, match="converge"):
        model(data, future, freq="D")
    result.mle_retvals["converged"] = True
    with pytest.raises(ValueError, match="Non-finite"):
        model(data, future, freq="D")


def test_first_step_of_differenced_vma() -> None:
    backend = pytest.importorskip("statsmodels.tsa.statespace.varmax")
    data, future = _frames(integrate=True)
    model = ss.varmax((0, 1), difference=1)
    predict = ss.state_space_quantiles(model, quantiles=[0.95])
    rows = predict(data, future.groupby("unique_id").head(1), freq="D")
    y = data.y.to_numpy().reshape(2, -1).T
    fit = backend.VARMAX(np.diff(y, axis=0), order=(0, 1)).fit(
        disp=False, maxiter=100
    )
    first = fit.get_forecast(steps=1)
    expected = (
        y[-1] + first.predicted_mean[0] + special.ndtri(0.95) * first.se_mean[0]
    )
    np.testing.assert_allclose(rows.prediction, expected)
