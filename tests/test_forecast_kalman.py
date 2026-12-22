# SPDX-License-Identifier: SUL-1.0
"""Independent dense Gaussian checks for the state-space forecasts."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast import KalmanSystem
from falak_ml.forecast import kalman
from falak_ml.forecast import kalman_samples


def _shared():
    return KalmanSystem(
        transition=[[1]],
        observation=[[1], [2]],
        process_cov=[[0.4]],
        observation_cov=[[1, 0.25], [0.25, 1.5]],
        initial_mean=[1.5],
        initial_cov=[[2]],
        series=["west", "east"],
    )


def _frame(values):
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=len(values)), "y": values}
    )


def test_partial_measurements_and_paths_match_dense_conditioning():
    """Compare posterior and joint paths with one Gaussian over all dates."""
    system = _shared()
    data = np.array([[1, 2], [np.nan, 5], [2, np.nan], [np.nan, np.nan]])
    filtered = system.filter(data)
    horizon = 2
    size = len(data) + horizon
    steps = np.arange(size)
    prior = 2 + 0.4 * np.minimum.outer(steps, steps)
    design = np.kron(np.eye(size), [[1], [2]])
    means = design @ np.full(size, 1.5)
    noise = np.kron(np.eye(size), system.observation_cov)
    observed = np.flatnonzero(np.isfinite(data.ravel()))
    selected = design[observed]
    cross = prior @ selected.T
    covariance = selected @ cross + noise[np.ix_(observed, observed)]
    difference = data.ravel()[observed] - means[observed]
    posterior = 1.5 + cross @ np.linalg.solve(covariance, difference)
    variance = prior - cross @ np.linalg.solve(covariance, cross.T)
    expected = stats.multivariate_normal.logpdf(difference, cov=covariance)
    assert filtered.log_likelihood == pytest.approx(expected)
    assert filtered.mean[-1, 0] == pytest.approx(posterior[len(data) - 1])
    assert filtered.covariance[-1, 0, 0] == pytest.approx(
        variance[len(data) - 1, len(data) - 1]
    )
    # Later data must never smooth the first filtered state.
    np.testing.assert_array_equal(
        filtered.mean[:1], system.filter(data[:1]).mean
    )
    expected_mean = (design @ posterior)[-4:]
    expected_cov = (design @ variance @ design.T + noise)[-4:, -4:]
    forecast_mean, forecast_cov = filtered.predict(horizon)
    np.testing.assert_allclose(forecast_mean.ravel(), expected_mean)
    np.testing.assert_allclose(forecast_cov[0], expected_cov[:2, :2])
    np.testing.assert_allclose(forecast_cov[1], expected_cov[2:, 2:])
    # Check covariance across both different time steps and different sensors.
    paths = filtered.sample(horizon, num_samples=80_000, seed=17)
    flat = paths.reshape(len(paths), -1)
    np.testing.assert_allclose(flat.mean(axis=0), expected_mean, atol=0.03)
    np.testing.assert_allclose(
        np.cov(flat, rowvar=False), expected_cov, atol=0.07, rtol=0.015
    )


def _dense_trend(values, horizon):
    """Conditions future second differences on historical ones directly."""
    second = np.diff(values, n=2)
    count = len(second)
    dimension = count + horizon
    operator = np.diff(np.eye(len(values) + horizon), n=2, axis=0)
    candidates = [0] if count == 1 else np.r_[0, np.logspace(-6, 4, 21)]
    fits = []
    for ratio in candidates:
        covariance = operator @ operator.T + ratio * np.eye(dimension)
        past = covariance[:count, :count]
        solution = np.linalg.solve(past, second)
        variance = (second @ solution) / count
        loss = count * np.log(variance) + np.linalg.slogdet(past)[1]
        fits.append((loss, covariance, solution, variance))
    _, covariance, solution, variance = min(fits, key=lambda fit: fit[0])
    cross = covariance[count:, :count]
    mean = cross @ solution
    conditional = variance * (
        covariance[count:, count:]
        - cross @ np.linalg.solve(covariance[:count, :count], cross.T)
    )
    lead = np.arange(1, horizon + 1)
    baseline = values[-1] + lead * (values[-1] - values[-2])
    integrate = np.maximum(lead[:, None] - lead + 1, 0)
    return (
        baseline + integrate @ mean,
        np.sqrt(np.diag(integrate @ conditional @ integrate.T)),
    )


@pytest.mark.parametrize(
    "values",
    [[1, 2, 4], [2, 3, 0, 2, 4, 3, 5], [1, 2, 4, 7, 9, 12, 15, 21, 28]],
)
def test_local_trend_matches_dense_likelihood_and_predictive_interval(values):
    """Verify both the estimated noise and its propagation to future leads."""
    expected, spread = _dense_trend(values, 3)
    data = _frame(values)
    point = forecast.predict(data, {"trend": kalman()}, horizon=3)
    levels = [0.05, 0.5, 0.95]
    distribution = forecast.probabilistic(
        data, {"trend": kalman_samples(quantiles=levels)}, horizon=3
    )
    np.testing.assert_allclose(point.prediction, expected)
    table = distribution.pivot(
        index="horizon", columns="quantile", values="prediction"
    )
    np.testing.assert_allclose(
        table, expected[:, None] + spread[:, None] * stats.norm.ppf(levels)
    )


def test_joint_panel_alignment():
    """Panel sorting cannot silently swap rows of a measurement matrix."""
    system = _shared()
    values = np.array([[1, 2], [3, 5], [4, 3], [2, 2]])
    data = pd.concat(
        [
            _frame(values[:, i]).assign(unique_id=key)
            for i, key in enumerate(system.series)
        ]
    ).sample(frac=1, random_state=5)
    trace = system.filter(values)
    model = kalman(system=system)
    point = forecast.predict(data, {"model": model}, horizon=2)
    table = point.pivot(
        index="horizon", columns="unique_id", values="prediction"
    )
    np.testing.assert_allclose(table[list(system.series)], trace.predict(2)[0])
    paths = forecast.probabilistic(
        data,
        {"model": kalman_samples(system=system, num_samples=10)},
        horizon=2,
    )
    table = paths.pivot(
        index=["sample", "horizon"], columns="unique_id", values="prediction"
    )
    np.testing.assert_allclose(
        table[list(system.series)],
        trace.sample(2, num_samples=10).reshape(-1, 2),
    )
    for ids in (None, ("west", "north")):
        wrong = kalman(system=dataclasses.replace(system, series=ids))
        with pytest.raises(ValueError, match="series"):
            forecast.predict(data, {"wrong": wrong}, horizon=2)


def test_unpublished_and_backtest_labels_do_not_affect_model():
    """Extrapolate through every withheld row, including exact cutoff ties."""
    data = _frame([1, 3, 6, 4, 8, 12, 16, 21, 27])
    data["available_at"] = data.ds + pd.Timedelta(2, unit="D")
    model = {"trend": kalman_samples(seed=23, num_samples=12)}
    result = forecast.probabilistic(data, model, horizon=2, windows=1)
    data.loc[5:, "y"] = -10000
    repeated = forecast.probabilistic(data, model, horizon=2, windows=1)
    np.testing.assert_array_equal(result.prediction, repeated.prediction)
    direct = forecast.probabilistic(
        data.iloc[:5].drop(columns="available_at"), model, horizon=4
    )
    np.testing.assert_allclose(
        result.prediction, direct.loc[direct.horizon > 2, "prediction"]
    )


@pytest.mark.parametrize("scale", [1e-170, 1e170])
def test_stable_across_units(scale):
    """Small and large finite observations must retain the same forecast."""
    values = np.array([3, 2, 7, -4, 9], dtype=float)
    model = {"trend": kalman_samples(quantiles=(0.1, 0.9))}
    base = forecast.probabilistic(_frame(values), model, horizon=4)
    actual = forecast.probabilistic(_frame(values * scale), model, horizon=4)
    np.testing.assert_allclose(actual.prediction / scale, base.prediction)


@pytest.mark.parametrize("slope", [0, 0.1, -2])
def test_no_spurious_noise_on_linear_trend(slope):
    """Extrapolate deterministic lines even with float roundoff."""
    data = _frame(slope * np.arange(1, 10))
    simulated = forecast.probabilistic(
        data, {"trend": kalman_samples(num_samples=8)}, horizon=2
    )
    np.testing.assert_allclose(
        simulated.prediction, (9 + simulated.horizon) * slope
    )


def test_rank_deficient_prior_and_precise_sensor():
    """Joseph form preserves noise tiny relative to prior uncertainty."""
    transition = np.eye(2)
    system = KalmanSystem(
        transition=transition,
        observation=[[1, 0]],
        process_cov=np.zeros((2, 2)),
        observation_cov=[[1e-25]],
        initial_mean=[0, 0],
        initial_cov=np.ones((2, 2)),
    )
    transition[0, 0] = -2
    with pytest.raises(ValueError):
        system.transition[0, 0] = 0
    trace = system.filter([1, 1])
    np.testing.assert_allclose(trace.covariance[-1], 5e-26, atol=0)
    np.testing.assert_allclose(trace.predict(2)[1], 1.5e-25, atol=0)
    assert np.isfinite(trace.sample(2)).all()


@pytest.mark.parametrize(
    "options",
    [
        {"observation": []},
        {"initial_mean": [np.inf]},
        {"initial_cov": [[-1]]},
        {"observation_cov": [[1, 0], [1, 1]]},
        {"observation_cov": [[1, 1], [1, 1]]},
        {"process_cov": [[np.nan]]},
        {"transition": [1]},
        {"series": ["east", "east"]},
        {"series": "ab"},
    ],
)
def test_invalid_system(options):
    """Require valid matrices and a clear mapping of channels."""
    with pytest.raises(ValueError):
        dataclasses.replace(_shared(), **options)


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [1, 2],
        [[1, np.inf]],
        [[1, 2, 3]],
        [["1", "2"]],
        np.ma.array([[1, 2]], mask=[[True, False]]),
    ],
)
def test_invalid_observations(invalid):
    """Only explicit NaNs may indicate a missing measurement."""
    with pytest.raises(ValueError):
        _shared().filter(invalid)


@pytest.mark.parametrize(
    "options", [{"num_samples": 0}, {"quantiles": (0.1, 0.1)}, {"seed": True}]
)
def test_invalid_distribution(options):
    """Reject ambiguous distribution requests at construction time."""
    with pytest.raises(ValueError):
        kalman_samples(**options)


def test_invalid_covariances_with_mixed_scales():
    """A large variance must never hide an indefinite submatrix."""
    system = KalmanSystem(
        observation=np.eye(3),
        transition=np.eye(3),
        process_cov=np.eye(3),
        observation_cov=np.eye(3),
        initial_mean=np.zeros(3),
        initial_cov=np.eye(3),
    )
    for off_diagonal in (2.0, -0.8):
        process = np.full((3, 3), off_diagonal)
        np.fill_diagonal(process, 1)
        process[0] *= 1e18
        process[:, 0] *= 1e18
        with pytest.raises(ValueError, match="semidefinite"):
            dataclasses.replace(system, process_cov=process)


def test_numerical_overflow_raises():
    """Reject diverging dynamics and out-of-range local trends clearly."""
    system = dataclasses.replace(_shared(), transition=[[1e250]])
    with pytest.raises(ValueError, match="unstable"):
        system.filter([[1, 2], [3, 4]])
    trace = system.filter([[1, 2]])
    with pytest.raises(ValueError, match="range"):
        trace.predict(2)
    with pytest.raises(ValueError, match="range"):
        trace.sample(2)
    with pytest.raises(ValueError, match="unstable"):
        forecast.predict(_frame([1e308, -1e308, 0]), {"m": kalman()}, horizon=1)


def test_history_and_system_validation():
    """Require enough rows to infer local noise or provide known dynamics."""
    with pytest.raises(ValueError, match="three"):
        forecast.predict(_frame([1, 2]), {"trend": kalman()}, horizon=1)
    with pytest.raises(TypeError, match="KalmanSystem"):
        kalman(system={})
