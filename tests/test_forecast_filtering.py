# SPDX-License-Identifier: SUL-1.0
"""Check signal filters against direct conditioning of finite Gaussian laws."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import linalg
from sklearn.gaussian_process import kernels

from falak_ml.forecast import filtering
from falak_ml.forecast.kalman_system import KalmanSystem


def test_rolling_partial_windows_and_centering():
    values = pd.DataFrame(
        {"a": [np.nan, 3, 7, np.nan, 12], "b": [2, 4, 6, 8, 10]},
        index=pd.date_range("2020-01-01", periods=5, tz="UTC"),
    )
    original = values.copy()
    result = filtering.moving_average_filter(values, 3)
    expected = np.array([[np.nan, 3, 5, 5, 9.5], [2, 3, 4, 6, 8]]).T
    np.testing.assert_allclose(result.mean, expected, equal_nan=True)
    expected_fill = values.astype(float)
    expected_fill.iloc[3, 0] = 5
    pd.testing.assert_frame_equal(result.imputed, expected_fill)
    pd.testing.assert_frame_equal(original, values)
    assert result.samples is None and result.std is None
    with pytest.raises(ValueError, match="posterior"):
        result.interval()
    centered = filtering.moving_average_filter(
        values, 4, centered=True, min_periods=2
    )
    np.testing.assert_allclose(centered.mean["b"], [3, 4, 5, 7, 8])
    np.testing.assert_allclose(centered.mean["a"], [np.nan, 5, 5, 22 / 3, 9.5])


def test_nullable_series_and_leading_gaps():
    source = pd.Series([None, 4, None, 10], name="price", dtype="Int64")
    result = filtering.moving_average_filter(source, 2)
    np.testing.assert_allclose(result.imputed["price"], [np.nan, 4, 4, 10])


@pytest.mark.parametrize(
    "bad",
    [
        [],
        np.ones((3, 1, 2)),
        np.ma.array([1.0, 2.0], mask=[False, True]),
        [True, False],
        [np.inf, 1.0],
        ["2"],
        [2**53 + 1],
        pd.Series([1, 2], index=[2, 1]),
        pd.Series([1, 2], index=[1, 1]),
        pd.DataFrame([[1, 2]], columns=["a", "a"]),
    ],
)
def test_rejects_invalid_values_and_ambiguous_order(bad):
    with pytest.raises(ValueError):
        filtering.moving_average_filter(bad, 2)


@pytest.mark.parametrize(
    "kwargs", [{"centered": 1}, {"min_periods": 4}, {"min_periods": 0}]
)
def test_rejects_bad_rolling_settings(kwargs):
    with pytest.raises(ValueError):
        filtering.moving_average_filter([1, 2], 3, **kwargs)


def test_gp_irregular_coordinates_and_missing_components():
    times = np.array([0.0, 1.0, 2.5, 3.0, 4.0])
    data = np.array([[1, np.nan], [np.nan, 2], [4, 1], [3, 0], [np.nan, 3]])
    options = {
        "coordinates": times,
        "kernel": kernels.RBF(1.5),
        "noise": 0.3,
        "normalize_y": False,
    }
    result = filtering.gaussian_process_filter(data, **options)
    sampled = filtering.gaussian_process_filter(
        data, samples=20000, seed=7, **options
    )
    np.testing.assert_allclose(result.std, sampled.std)
    np.testing.assert_allclose(result.mean, sampled.mean)
    low, high = result.interval(0.95)
    np.testing.assert_allclose(high - low, 2 * 1.95996398454 * result.std)
    with pytest.raises(ValueError, match="quantiles"):
        result.interval(1.5)
    prior = np.exp(-0.5 * ((times[:, None] - times) / 1.5) ** 2)
    for i, y in enumerate(data.T):
        used = np.isfinite(y)
        obs = prior[np.ix_(used, used)] + 0.3 * np.eye(used.sum())
        gain = prior[:, used] @ np.linalg.inv(obs)
        mean = gain @ y[used]
        covariance = prior - gain @ prior[used]
        np.testing.assert_allclose(result.mean[i], mean, atol=1e-12)
        np.testing.assert_allclose(result.std[i] ** 2, covariance.diagonal())
        np.testing.assert_allclose(result.imputed[i][used], y[used])
        draws = sampled.samples[:, :, i]
        np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.02)
        np.testing.assert_allclose(np.cov(draws.T), covariance, atol=0.02)


def test_gp_standardization_and_reproducibility():
    values = np.array([1, 2, np.nan, 3])
    result = filtering.gaussian_process_filter(values, samples=8)
    scaled = filtering.gaussian_process_filter(values * 2 + 30, samples=8)
    np.testing.assert_allclose(scaled.samples, result.samples * 2 + 30)
    np.testing.assert_allclose(scaled.std, result.std * 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"noise": 0.0},
        {"noise": True},
        {"noise": np.inf},
        {"seed": False},
        {"samples": 0},
        {"normalize_y": "no"},
        {"coordinates": [1, 1]},
        {"coordinates": [1, np.inf]},
        {"coordinates": [1, 2, 3]},
    ],
)
def test_rejects_invalid_gaussian_process_settings(kwargs):
    with pytest.raises(ValueError):
        filtering.gaussian_process_filter([1, 2], **kwargs)


def test_gp_rejects_an_unobserved_component():
    with pytest.raises(ValueError, match="every component"):
        filtering.gaussian_process_filter([[1, np.nan]])


@pytest.mark.parametrize(
    ("level", "samples", "error"),
    # Some systems notice NaN only after the solve.
    [(-1.0, 1, "Unstable"), (np.nan, None, "Unstable|Nonfinite")],
)
def test_gp_rejects_invalid_posterior(level, samples, error):
    # A large noise term can hide a bad signal kernel in the training solve.
    kernel = kernels.ConstantKernel(level, constant_value_bounds="fixed")
    with pytest.raises(ValueError, match=error):
        filtering.gaussian_process_filter(
            [3], kernel=kernel, noise=2.0, samples=samples
        )


def test_gp_needs_noise_for_almost_equal_times():
    with pytest.raises(ValueError, match="raise noise"):
        filtering.gaussian_process_filter(
            [1, 2], coordinates=[0, 1e-12], noise=1e-300
        )


def _system():
    return KalmanSystem(
        transition=[[1.0, 0.2], [0.0, 0.8]],
        observation=[[1.0, 0.0], [1.0, 2.0]],
        initial_mean=[1.0, 0.0],
        initial_cov=[[2.0, 0.1], [0.1, 0.5]],
        process_cov=[[0.4, -0.1], [-0.1, 0.3]],
        observation_cov=np.diag([0.5, 1.0]),
        series=("a", "b"),
    )


def _data():
    return np.array([[1, np.nan], [np.nan, np.nan], [2, 3], [np.nan, 6]])


def _condition(system, values):
    """Forms one large Gaussian over the entire state trajectory."""
    steps = len(values)
    identity = np.eye(steps)
    dynamics = np.kron(np.eye(steps, k=-1), system.transition)
    impulse = np.linalg.inv(np.eye(len(dynamics)) - dynamics)
    initial = np.zeros(len(dynamics))
    initial[:2] = system.initial_mean
    shocks = [system.initial_cov] + [system.process_cov] * (steps - 1)
    mean = impulse @ initial
    covariance = impulse @ linalg.block_diag(*shocks) @ impulse.T
    response = np.kron(identity, system.observation)
    noise = np.kron(identity, system.observation_cov)
    known = np.isfinite(values.ravel())
    matrix = response[known]
    observed = matrix @ covariance @ matrix.T + noise[np.ix_(known, known)]
    gain = covariance @ matrix.T @ np.linalg.inv(observed)
    updated = mean + gain @ (values.ravel()[known] - matrix @ mean)
    return updated, covariance - gain @ matrix @ covariance, response


def test_smoothing_and_joint_paths_match_direct_conditioning():
    system = dataclasses.replace(
        _system(), observation_cov=[[1, 0.4], [0.4, 0.5]]
    )
    values = _data()
    state, covariance, design = _condition(system, values)
    signal = design @ state
    spread = design @ covariance @ design.T
    result = filtering.kalman_filter(values, system, smooth=True, samples=30000)
    assert list(result.mean) == ["a", "b"]
    np.testing.assert_allclose(result.mean.to_numpy().ravel(), signal)
    np.testing.assert_allclose(
        result.std.to_numpy().ravel() ** 2, spread.diagonal()
    )
    paths = result.samples.reshape(30000, -1)
    np.testing.assert_allclose(paths.mean(axis=0), signal, atol=0.04)
    np.testing.assert_allclose(np.cov(paths.T), spread, atol=0.06)
    repeated = filtering.kalman_filter(
        values, system, smooth=True, samples=30000
    )
    np.testing.assert_array_equal(repeated.samples, result.samples)


def test_no_future_leakage_in_forward_mode():
    system = _system()
    values = _data()
    original = filtering.kalman_filter(values, system)
    values[-1] = 1000
    changed = filtering.kalman_filter(values, system)
    pd.testing.assert_frame_equal(
        original.mean.iloc[:-1], changed.mean.iloc[:-1]
    )
    smoothed = filtering.kalman_filter(values, system, smooth=True)
    assert smoothed.mean.iloc[0, 0] != original.mean.iloc[0, 0]
    np.testing.assert_allclose(smoothed.mean.iloc[-1], changed.mean.iloc[-1])


def test_singular_dynamics_and_no_observations():
    system = dataclasses.replace(
        _system(), initial_cov=np.diag([0.5, 0]), process_cov=np.zeros((2, 2))
    )
    signal = filtering.kalman_filter(
        np.full((4, 2), np.nan), system, smooth=True, samples=5
    )
    np.testing.assert_allclose(signal.mean, 1.0)
    np.testing.assert_allclose(signal.std**2, 0.5)
    np.testing.assert_allclose(signal.samples[:, 1:], signal.samples[:, :-1])


def test_em_matches_direct_expected_squares_and_improves_fit():
    system = _system()
    values = _data()
    state, covariance, design = _condition(system, values)
    disturbances = (
        np.eye(len(state))[2:] - np.kron(np.eye(4, k=-1), system.transition)[2:]
    )
    error = disturbances @ state
    second = disturbances @ covariance @ disturbances.T + np.outer(error, error)
    expected_q = np.mean(
        [second[i : i + 2, i : i + 2] for i in range(0, 6, 2)], axis=0
    )
    variance = np.diag(design @ covariance @ design.T)
    expected_r = np.nanmean(
        ((values.ravel() - design @ state) ** 2 + variance).reshape(
            values.shape
        ),
        axis=0,
    )
    fitted = filtering.fit_kalman_noise(values, system, iterations=1)
    np.testing.assert_allclose(fitted.process_cov, expected_q)
    np.testing.assert_allclose(fitted.observation_cov, np.diag(expected_r))
    assert (
        fitted.filter(values).log_likelihood
        > system.filter(values).log_likelihood
    )
    final = filtering.fit_kalman_noise(values, fitted, iterations=5)
    assert (
        final.filter(values).log_likelihood
        > fitted.filter(values).log_likelihood
    )
    np.testing.assert_array_equal(system.observation_cov, np.diag([0.5, 1]))


def test_em_variance_floor_and_named_columns():
    data = pd.DataFrame(_data(), columns=["a", "b"])
    fitted = filtering.fit_kalman_noise(
        data, _system(), iterations=1, floor=10.0
    )
    np.testing.assert_allclose(fitted.process_cov, np.eye(2) * 10, atol=1e-12)
    np.testing.assert_allclose(fitted.observation_cov, np.eye(2) * 10)
    with pytest.raises(ValueError, match="series order"):
        filtering.kalman_filter(data[["b", "a"]], fitted)


def test_rejects_ambiguous_kalman_options():
    data, system = _data(), _system()
    with pytest.raises(ValueError, match="KalmanSystem"):
        filtering.kalman_filter(data, None)
    with pytest.raises(ValueError, match="Width"):
        filtering.kalman_filter(data[:, 0], system)
    with pytest.raises(ValueError, match="smooth=True"):
        filtering.kalman_filter(data, system, samples=10)
    with pytest.raises(ValueError, match="floor"):
        filtering.fit_kalman_noise(data, system, floor=0)
    with pytest.raises(ValueError, match="two observed"):
        filtering.fit_kalman_noise(data[:1], system)
    with pytest.raises(ValueError, match="diagonal"):
        filtering.fit_kalman_noise(
            data,
            dataclasses.replace(system, observation_cov=[[1, 0.1], [0.1, 1]]),
        )
