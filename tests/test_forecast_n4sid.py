# SPDX-License-Identifier: SUL-1.0
"""Numerical, release and simulation checks for joint N4SID forecasting."""

import numpy as np
import pandas as pd
import pytest
from scipy import linalg
from scipy import stats

from falak_ml import forecast


def _experiment(noise=0.05, n=2050):
    """A controlled two-state system with separately observed outputs."""
    rng = np.random.default_rng(17)
    transition = np.array([[0.7, 0.25], [-0.2, 0.85]])
    control = np.array([[0.8], [0.3]])
    observation = np.array([[1.0, 0.25], [-0.4, 0.8]])
    feedthrough = np.array([[0.1], [-0.1]])
    state = np.zeros(2)
    inputs = rng.standard_normal((n, 1))
    values = []
    for u in inputs:
        measurement, process = noise * rng.standard_normal((2, 2))
        values.append(observation @ state + feedthrough @ u + measurement)
        state = transition @ state + control @ u + process
    return (
        np.array(values),
        inputs,
        (transition, control, observation, feedthrough),
    )


def _response(transition, control, observation, feedthrough):
    """Evaluates the first nine Markov parameters independent of state basis."""
    return np.hstack(
        [feedthrough]
        + [
            observation @ np.linalg.matrix_power(transition, i) @ control
            for i in range(8)
        ]
    )


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_reference(noise):
    """Recover the generating dynamics and forecast withheld observations."""
    values, inputs, truth = _experiment(noise=noise)
    fit = forecast.fit_n4sid(values[:2000], inputs=inputs[:2000], center=False)
    assert isinstance(fit, forecast.N4SIDFit)
    np.testing.assert_allclose(
        np.linalg.eigvals(fit.transition),
        np.linalg.eigvals(truth[0]),
        atol=0.04 * noise + 1e-10,
        rtol=0,
    )
    estimated = _response(
        fit.transition, fit.control, fit.observation, fit.feedthrough
    )
    np.testing.assert_allclose(
        estimated, _response(*truth), atol=0.12 * noise + 1e-10, rtol=0
    )
    assert np.all(np.diff(fit.singular_values) <= 0)
    mean, cov = fit.predict(50, inputs=inputs[2000:])
    error = np.abs(mean - values[2000:])
    assert np.sqrt(np.mean(error**2)) < 2 * noise + 1e-10
    if noise:
        upper = stats.norm.ppf(0.975) * np.sqrt(cov.diagonal(axis1=1, axis2=2))
        assert 0.85 < (error < upper).mean() < 1


def _influence(fit, shocks):
    """Propagates a specific set of shocks in chronological order."""
    size = len(fit.state)
    state = shocks[:size]
    steps = shocks[size:].reshape(-1, len(fit.noise_cov))
    outputs = []
    for noise in steps:
        outputs.append(fit.observation @ state + noise[size:])
        state = fit.transition @ state + noise[:size]
    return np.ravel(outputs)


def test_joint_covariance():
    """Compare all covariance entries against a stacked Gaussian model."""
    values, inputs, _ = _experiment(n=420)
    fit = forecast.fit_n4sid(values[:-4], inputs=inputs[:-4])
    assert np.linalg.norm(fit.noise_cov[:2, 2:]) > 1e-5
    shocks = linalg.block_diag(fit.state_cov, *([fit.noise_cov] * 4))
    effects = np.stack([_influence(fit, x) for x in np.eye(len(shocks))])
    expected = effects.T @ shocks @ effects
    joint = fit.covariance(4)
    np.testing.assert_allclose(joint.reshape(8, 8), expected, atol=1e-15)
    mean, cov = fit.predict(4, inputs=inputs[-4:])
    np.testing.assert_allclose(cov, [joint[i, :, i] for i in range(4)])
    draws = fit.sample(4, inputs=inputs[-4:], num_samples=40000, seed=5)
    assert draws.shape == (40000, 4, 2)
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.002)
    np.testing.assert_allclose(
        np.cov(draws.reshape(len(draws), -1).T), expected, atol=0.0002
    )


def test_uncontrolled():
    """An autonomous stochastic system supports univariate and joint fits."""
    values, _, _ = _experiment(n=420)
    for data in [values, values[:, 0]]:
        fit = forecast.fit_n4sid(data)
        mean, cov = fit.predict(3)
        assert mean.shape == (3, fit.observation.shape[0])
        assert cov.shape == (3, mean.shape[1], mean.shape[1])
        assert np.isfinite(mean).all()
        assert np.linalg.eigvalsh(cov).min() > 0
        np.testing.assert_allclose(
            fit.sample(5, num_samples=6)[:, :3], fit.sample(3, num_samples=6)
        )
        with pytest.raises(ValueError, match="read-only"):
            fit.transition[0, 0] = 2
        with pytest.raises(ValueError, match="Expected 0 inputs"):
            fit.predict(3, inputs=np.ones(3))


def test_units():
    """Mean, conditional covariance and control effects respect units."""
    y, u, _ = _experiment(n=360)
    fit = forecast.fit_n4sid(y[:-5], inputs=u[:-5])
    means, cov = fit.predict(5, inputs=u[-5:])
    units = np.array([1e-3, 20.0])
    adjusted = forecast.fit_n4sid(y[:-5] * units + 8, inputs=u[:-5, 0] * 3 - 4)
    shifted, spread = adjusted.predict(5, inputs=u[-5:] * 3 - 4)
    np.testing.assert_allclose(shifted, means * units + 8)
    np.testing.assert_allclose(spread, cov * np.outer(units, units), atol=1e-10)


def _frame():
    """Builds an irregularly ordered panel with duplicate row labels."""
    y, u, _ = _experiment(n=130)
    days = pd.date_range("2020-01-01", periods=len(y))
    return pd.concat(
        pd.DataFrame({"unique_id": name, "ds": days, "y": values, "u": u[:, 0]})
        for name, values in zip(["a", "b"], y.T, strict=True)
    ).sample(frac=1, random_state=89)


@pytest.mark.parametrize("kind", ["sample", "quantile", "point"])
def test_panel(kind):
    """Verify every future row on shuffled data with shared controls."""
    data = _frame()
    history = data[data.index < 126]
    future = data[data.index >= 126].drop(columns="y")
    values, inputs, _ = _experiment(n=130)
    fit = forecast.fit_n4sid(values[:-4], inputs=inputs[:-4])
    mean, cov = fit.predict(4, inputs=inputs[-4:])
    if kind == "sample":
        model = forecast.n4sid_samples(num_samples=5)
        expected = fit.sample(4, num_samples=5, inputs=inputs[-4:]).transpose(
            1, 2, 0
        )
    elif kind == "quantile":
        levels = [0.9, 0.5, 0.1]
        model = forecast.n4sid_samples(quantiles=levels)
        scale = np.sqrt(cov.diagonal(axis1=1, axis2=2))
        expected = mean[..., None] + scale[..., None] * stats.norm.ppf(levels)
    else:
        model = forecast.n4sid()
        expected = mean[..., None]
    rows = model(history, future, freq="D")
    width = expected.shape[-1]
    for key in ["unique_id", "ds"]:
        np.testing.assert_array_equal(rows[key], future[key].repeat(width))
    positions = future.unique_id.map({"a": 0, "b": 1}).to_numpy()
    np.testing.assert_allclose(
        rows.prediction, expected[future.index - 126, positions].ravel()
    )


def test_unpublished():
    """Simulate the full delay and consult only released measurements."""
    data = _frame()
    data["available_at"] = data.ds + pd.Timedelta(days=2)
    data["known_at"] = data.ds - pd.Timedelta(days=6)

    def run():
        return forecast.probabilistic(
            data,
            {"m": forecast.n4sid_samples(num_samples=7, seed=4)},
            known=("u",),
            horizon=(1, 4),
            windows=1,
        )

    result = run()
    assert set(result.horizon) == {1, 4}
    assert result.bridge.eq(2).all()
    values, inputs, _ = _experiment(n=130)
    fit = forecast.fit_n4sid(values[:-6], inputs=inputs[:-6])
    expected = fit.sample(6, inputs=inputs[-6:], num_samples=7, seed=4)
    ordered = result.sort_values(["sample", "horizon", "unique_id"])
    np.testing.assert_allclose(ordered.prediction, expected[:, [2, 5]].ravel())
    data.loc[data.index >= 124, "y"] = 1e10
    pd.testing.assert_frame_equal(
        result.drop(columns="actual"), run().drop(columns="actual")
    )
    data.loc[data.index == 124, "known_at"] = data.ds.max()
    with pytest.raises(ValueError, match="known_at"):
        run()


def test_panel_inputs():
    """Bind independent controls on training dates and reject ambiguity."""
    data = _frame()
    model = forecast.n4sid()
    boundary = data.index == 129

    def call():
        return model(
            data[~boundary], data[boundary].drop(columns="y"), freq="D"
        )

    data.loc[boundary & data.unique_id.eq("a"), "u"] += 0.1
    with pytest.raises(ValueError, match="Shared inputs"):
        call()
    mask = data.unique_id.eq("a")
    data.loc[mask, "u"] = np.random.default_rng(5).normal(size=sum(mask))
    assert np.isfinite(call().prediction).all()
    data = data.drop(columns="u")
    assert np.isfinite(call().prediction).all()


@pytest.mark.parametrize(
    "options,match",
    [
        ({"order": True}, "order"),
        ({"block_rows": 2}, "block_rows"),
        ({"seed": -1}, "seed"),
        ({"num_samples": 0}, "num_samples"),
        ({"quantiles": [0.4, 0.4]}, "distinct"),
    ],
)
def test_structure(options, match):
    """Reject invalid structure or sampling options before training."""
    with pytest.raises(ValueError, match=match):
        forecast.n4sid_samples(**options)


def test_degenerate():
    """Refuse ill-defined inputs, insufficient rank and invalid matrices."""
    y, u, _ = _experiment(n=90)
    with pytest.raises(TypeError, match="boolean"):
        forecast.n4sid(center=1)
    with pytest.raises(ValueError, match="align"):
        forecast.fit_n4sid(y, inputs=u[:-1])
    with pytest.raises(ValueError, match="Constant"):
        forecast.fit_n4sid(y, inputs=np.ones(90))
    with pytest.raises(ValueError, match="excitation"):
        forecast.fit_n4sid(y, inputs=np.arange(90))
    with pytest.raises(ValueError, match="observations required"):
        forecast.fit_n4sid(y[:10])
    with pytest.raises(ValueError, match="Predictive rank"):
        forecast.fit_n4sid(0.98 ** np.arange(90), center=False)
    with pytest.raises(ValueError, match="shape"):
        forecast.fit_n4sid(y[None])
    with pytest.raises(ValueError, match="Masked"):
        forecast.fit_n4sid(np.ma.masked_equal(y, y[5, 0]))
    with pytest.raises(ValueError, match="finite"):
        forecast.fit_n4sid([1.0, np.nan] * 45)
    with pytest.raises(ValueError, match="unstable"):
        forecast.fit_n4sid(np.full(100, 1e308))
    with pytest.raises(ValueError, match="Rescale"):
        forecast.fit_n4sid(y * 1e-180, inputs=u)
    fit = forecast.fit_n4sid(y, inputs=u)
    with pytest.raises(ValueError, match="1 inputs"):
        fit.predict(4)
    with pytest.raises(ValueError, match="future inputs shape"):
        fit.sample(4, inputs=u[:3])
