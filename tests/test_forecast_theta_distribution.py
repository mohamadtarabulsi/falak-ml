# SPDX-License-Identifier: SUL-1.0
"""Independent path and covariance checks for Theta distributions."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast.theta import fit_theta
from falak_ml.forecast.theta_distribution import (
    theta_quantiles,
    theta_samples,
)


def _values(n=62):
    """Positive history with an upward trend, a stochastic level and phases."""
    noise = np.random.default_rng(123).normal(size=n).cumsum()
    trend = 100 + np.arange(n) * 0.6 + noise
    return trend * np.resize([1.15, 0.94, 0.91], n)


def _data(values, delay=0):
    """Returns a regular series with explicit publication dates."""
    days = pd.date_range("2021-01-01", periods=len(values))
    return pd.DataFrame(
        {
            "ds": days,
            "y": values,
            "available_at": days + pd.Timedelta(delay, "D"),
        }
    )


def _reference(fit, values, errors):
    """Recompute the full OLS line and SES history at every simulated step."""
    profile = np.resize(fit.seasonal, len(values) + len(errors))
    effect = profile[: len(values)]
    adjusted = values / effect if fit.multiplicative else values - effect
    history = list(adjusted)
    forecasts = []
    for shock, phase in zip(errors, profile[len(values) :], strict=True):
        line = history if fit.model.startswith("D") else adjusted
        slope, intercept = np.polyfit(np.arange(1, len(line) + 1), line, deg=1)
        time = np.arange(len(history))
        decay = 1 - fit.alpha
        weights = fit.alpha * decay**time
        level = (
            decay ** len(history) * fit.initial_level + weights @ history[::-1]
        )
        offset = intercept * decay ** len(history) + slope * (
            1 + np.sum(decay ** (time + 1))
        )
        outcome = level + (1 - 1 / fit.theta) * offset + shock
        history.append(outcome)
        forecasts.append(
            outcome * phase if fit.multiplicative else outcome + phase
        )
    return np.array(forecasts)


@pytest.mark.parametrize("model", ["STM", "DSTM", "OTM", "DOTM"])
@pytest.mark.parametrize("kind", ["additive", "multiplicative"])
def test_joint_distribution(model, kind):
    """Compare every path and every covariance entry with repeated OLS fits."""
    values = _values()
    fit = fit_theta(
        values, model=model, period=3, seasonality=True, decomposition=kind
    )
    shocks = np.random.default_rng(34).normal(
        scale=np.sqrt(fit.mse), size=(6, 4)
    )
    paths = fit.sample(6, num_samples=4, seed=34)
    for draws, path in zip(shocks.T, paths.T, strict=True):
        np.testing.assert_allclose(
            path, _reference(fit, values, draws), atol=1e-10, rtol=0
        )

    zero = _reference(fit, values, np.zeros(6))
    impulses = np.array([_reference(fit, values, e) - zero for e in np.eye(6)])
    cov = fit.mse * impulses.T @ impulses
    np.testing.assert_allclose(fit.covariance(6), cov, atol=1e-10, rtol=0)
    low, high = fit.interval(6, coverage=0.8)
    np.testing.assert_allclose(
        fit.quantiles(6, quantiles=(0.9, 0.5, 0.1)).T, [high, zero, low]
    )
    np.testing.assert_allclose(
        high, zero + stats.norm.ppf(0.9) * np.sqrt(np.diag(cov))
    )


def test_weekly_totals():
    """Covariance across leads matters for totals after a two-day gap."""
    fit = fit_theta(_values(), model="DSTM", period=3, seasonality=True)
    paths = fit.sample(9, num_samples=40000, seed=7)[2:]
    totals = paths.sum(axis=0)
    covariance = fit.covariance(9)[2:, 2:]
    assert totals.var() == pytest.approx(covariance.sum(), rel=0.02)
    assert totals.var() > 3 * np.trace(covariance)
    assert totals.mean() == pytest.approx(fit.predict(9)[2:].sum(), abs=0.4)


def test_constant_replay():
    """A deterministic fitted state must have zero conditional variance."""
    fit = fit_theta([3.0] * 15)
    np.testing.assert_allclose(fit.sample(4, num_samples=3), 3)
    np.testing.assert_allclose(fit.quantiles(4), 3)
    np.testing.assert_array_equal(fit.covariance(4), np.zeros((4, 4)))


@pytest.mark.parametrize("kind", ["sample", "quantile"])
def test_releases(kind):
    """Unpublished data never changes the state or shortens the simulation."""
    raw = _values()
    samples = kind == "sample"
    recipe = (
        theta_samples(period=3, num_samples=23, seed=13)
        if samples
        else theta_quantiles(period=3)
    )
    rows = forecast.probabilistic(_data(raw, delay=2), {"m": recipe}, horizon=3)
    assert rows.bridge.eq(2).all()
    raw[-2:] = -100000
    changed = forecast.probabilistic(
        _data(raw, delay=2), {"m": recipe}, horizon=3
    )
    pd.testing.assert_frame_equal(rows, changed)
    fit = fit_theta(raw[:-2], period=3)
    expected = (
        fit.sample(5, num_samples=23, seed=13) if samples else fit.quantiles(5)
    )
    np.testing.assert_allclose(rows.prediction, expected[2:].ravel())


def test_unsorted_panel():
    """Keep the submitted keys, distinct series and user-specified levels."""
    data = _data(_values(24)).drop(columns="available_at")
    history = pd.concat([data.assign(unique_id=name) for name in ("b", "a")])
    history = history.sample(frac=1, random_state=1)
    future = pd.DataFrame(
        {
            "unique_id": ["b", "a", "a", "b"],
            "ds": pd.to_datetime(["2021-01-26", "2021-01-25"] * 2),
        }
    )
    paths = theta_samples(model="STM", num_samples=9)
    levels = (0.9, 0.1)
    bands = theta_quantiles(model="STM", quantiles=levels)
    samples = paths(history, future, freq="D")
    summary = bands(history, future, freq="D")
    for rows, count in [(summary, 2), (samples, 9)]:
        pd.testing.assert_frame_equal(
            rows[["unique_id", "ds"]].iloc[::count].reset_index(drop=True),
            future,
        )
    fit = fit_theta(data.y, model="STM")
    a = fit.sample(2, num_samples=9)
    b = fit.sample(2, num_samples=9, seed=1)
    assert not np.array_equal(a, b)
    np.testing.assert_allclose(
        samples.prediction.to_numpy().reshape(4, 9), [b[1], a[0], a[1], b[0]]
    )
    np.testing.assert_allclose(summary["quantile"], np.tile(levels, 4))
    np.testing.assert_allclose(
        summary.prediction.to_numpy().reshape(4, 2),
        fit.quantiles(2, quantiles=levels)[[1, 0, 1, 0]],
    )


def test_validation():
    """Reject invalid model, quantile, draw and horizon requests immediately."""
    fit = fit_theta(_values())
    with pytest.raises(ValueError, match="model"):
        theta_samples(model="x")
    with pytest.raises(ValueError, match="seed"):
        theta_samples(seed=True)
    with pytest.raises(ValueError, match="num_samples"):
        fit.sample(4, num_samples=0)
    for levels in [None, (), [0.5, 0.5], [1.1]]:
        with pytest.raises(ValueError, match="quantile"):
            fit.quantiles(4, quantiles=levels)
        with pytest.raises(ValueError, match="quantile"):
            theta_quantiles(quantiles=levels)
    for method in (fit.sample, fit.covariance, fit.quantiles):
        with pytest.raises(ValueError, match="horizon"):
            method(False)
