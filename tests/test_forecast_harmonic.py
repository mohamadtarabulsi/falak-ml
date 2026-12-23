# SPDX-License-Identifier: SUL-1.0
"""Tests multi-cycle smoothing against known signals and direct recursions."""

import math

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import fit_harmonic
from falak_ml.forecast import harmonic
from falak_ml.forecast import harmonic_states


def _signal(time):
    """Combine a trend, a Nyquist term and two pairs of seasonal states."""
    return (
        1
        + 0.8 * time
        + np.cos(time * 2 * np.pi / 7)
        + np.sin(time * 4 * np.pi / 12.5)
        + 2 * np.cos(time * np.pi)
    )


def test_cycles_and_shared_harmonics():
    """A second harmonic of 14 must not double-count the period of seven."""
    values = _signal(np.arange(176))
    fit = fit_harmonic(values[:140], (14, 7, 12.5, 2))
    assert fit.trend == "linear"
    assert set(fit.terms) == {(7, 1 / 7), (12.5, 2 / 12.5), (2, 0.5)}
    assert len(fit.gamma) == 3
    np.testing.assert_allclose(fit.fitted, values[:140], atol=1e-10)
    np.testing.assert_allclose(fit.predict(36), values[140:], atol=1e-10)
    np.testing.assert_array_equal(fit.predict(5), fit.predict(36)[:5])
    assert not fit.fitted.flags.writeable


def _rush():
    """Two weeks of hours with a short morning peak, clean and noisy."""
    hours = np.arange(24 * 14) % 24
    values = 50 + 20 * np.exp(-(((hours - 8) / 1.5) ** 2))
    return values, values + np.random.default_rng(4).normal(size=len(hours)) / 2


def test_default_follows_a_sharp_peak():
    """A short daily rush needs more than a few frequencies."""
    values, noisy = _rush()
    fit = fit_harmonic(noisy[:-48], [24])
    assert len(fit.terms) > 3
    error = np.abs(fit.predict(48) - values[-48:])
    assert error.max() < 1
    few = fit_harmonic(noisy[:-48], [24], max_harmonics=3)
    assert np.abs(few.predict(48) - values[-48:]).max() > 4


def test_default_keeps_the_smaller_model():
    """Ten frequencies also pick up noise that swings for a few steps."""
    noise = np.random.default_rng(4).normal(size=200)
    for step in range(2, 200):
        noise[step] += 0.8 * noise[step - 1] - 0.64 * noise[step - 2]
    values = 50 + 3 * np.cos(math.tau * np.arange(200) / 40) + noise
    few, many = (fit_harmonic(values, [40], max_harmonics=n) for n in (3, 10))
    assert len(few.terms) < len(many.terms) and few.aicc < many.aicc
    fit = fit_harmonic(values, [40])
    assert fit.terms == few.terms and fit.aicc == few.aicc


@pytest.mark.parametrize("limit", [None, 2])
def test_saved_limit(tmp_path, limit):
    """A reopened Predictor searches as many frequencies as before."""
    _, noisy = _rush()
    data = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=len(noisy), freq="h")}
    ).assign(y=noisy)
    recipe = harmonic([24], max_harmonics=limit)
    fitted = forecast.Predictor(24, freq="h").fit_single(data, recipe)
    fitted.save(tmp_path / "harmonic")
    direct = fit_harmonic(noisy, [24], max_harmonics=limit).predict(24)
    for predictor in (fitted, forecast.Predictor.load(tmp_path / "harmonic")):
        np.testing.assert_allclose(predictor.predict().prediction, direct)


def test_damped_trend_estimates_the_decay():
    """A diminishing increment should converge to a finite level."""
    series = np.cumsum(0.92 ** np.arange(165))
    fit = fit_harmonic(series[:140])
    assert fit.trend == "damped"
    assert fit.damping == pytest.approx(0.92, abs=0.001)
    assert not fit.terms
    np.testing.assert_allclose(fit.predict(25), series[140:], atol=0.001)


def _direct(y, fit, initial):
    """Rotate each pair as a complex number, using zero future shocks."""
    level, slope, alternating, real, imaginary = initial
    season = complex(real, imaginary)
    rotation = np.exp(-2j * np.pi / 7)
    predictions = []
    for index in range(len(y) + 6):
        slope *= fit.damping
        level += slope
        alternating *= -1
        season *= rotation
        point = level + alternating + season.real
        predictions.append(point)
        if index < len(y):
            error = y[index] - point
            level += fit.alpha * error
            slope += fit.beta * error
            alternating += fit.gamma[0] * error
            season += fit.gamma[1] * error
    return np.asarray(predictions)


def test_profile_matches_direct_filter_with_changing_amplitude():
    """Re-estimate all initial states with five independent basis runs."""
    time = np.arange(140)
    values = (
        np.sin(time * 2 * np.pi / 7) * (1 + (time > 70) * 2)
        + 4 * np.cos(np.pi * time)
        + time / 12
        + np.random.default_rng(21).normal(size=len(time)) * 0.05
    )
    fit = fit_harmonic(values, (7, 2), trend="linear", max_harmonics=1)
    assert fit.terms == ((2, 0.5), (7, 1 / 7))
    assert fit.gamma[1] > fit.gamma[0]
    baseline = _direct(values, fit, np.zeros(5))
    effects = np.column_stack(
        [_direct(values, fit, row) - baseline for row in np.eye(5)]
    )
    initial, *_ = np.linalg.lstsq(
        effects[:-6], values - baseline[:-6], rcond=None
    )
    expected = _direct(values, fit, initial)
    np.testing.assert_allclose(fit.fitted, expected[:-6], atol=1e-9)
    np.testing.assert_allclose(fit.predict(6), expected[-6:], atol=1e-9)
    # The seasonal filter tracks the new amplitude, unlike a fixed Fourier fit.
    static = np.column_stack(
        (
            np.ones(len(time)),
            time,
            (-1.0) ** time,
            np.sin(2 * np.pi * time / 7),
            np.cos(2 * np.pi * time / 7),
        )
    )
    fixed = static @ np.linalg.lstsq(static, values, rcond=None)[0]
    assert (
        np.linalg.norm(values - fit.fitted) < np.linalg.norm(values - fixed) / 2
    )


def test_no_cycles_and_insufficient_repetitions():
    """A level uses fewer parameters than a trend for an exact constant."""
    fit = fit_harmonic(np.full(60, -3.5))
    assert fit.trend == "none"
    assert fit.terms == fit.gamma == ()
    np.testing.assert_array_equal(fit.predict(3), [-3.5] * 3)
    small = np.cos(np.arange(9) * 2 * np.pi / 5)
    assert not fit_harmonic(small, [5]).terms
    # A damped seasonal candidate would exhaust the degrees of freedom.
    assert not fit_harmonic([1, 2] * 4, [2], trend="damped").terms


def test_panel_predict_honors_release_times_and_series():
    """Walk over the unpublished tail without reading its labels."""
    time = np.arange(42)
    dates = pd.date_range("2025-01-01", periods=len(time))
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["east", "west"], len(time)),
            "ds": np.tile(dates, 2),
            "y": np.r_[time, np.cos(2 * np.pi * time / 7)],
        }
    )
    data["available_at"] = data.ds + pd.Timedelta(2, unit="D")
    models = {"wave": harmonic([7], trend="linear")}
    expected = forecast.predict(data, models, horizon=3)
    data.loc[data.ds >= dates[-2], "y"] = -1e6
    actual = forecast.predict(data, models, horizon=3)
    pd.testing.assert_frame_equal(actual, expected)
    np.testing.assert_allclose(
        actual[actual.unique_id == "east"].prediction, [42, 43, 44], atol=1e-9
    )
    np.testing.assert_allclose(
        actual[actual.unique_id == "west"].prediction,
        np.cos(2 * np.pi * np.arange(3) / 7),
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "bad", [None, 7, [], [0], [True], [2, 2.0], [np.nan], [np.inf], [[3]], "24"]
)
def test_invalid_cycles(bad):
    with pytest.raises(ValueError, match="periods"):
        harmonic(bad)


@pytest.mark.parametrize(
    "bad",
    [
        [1, np.nan],
        [1, np.inf],
        [1j],
        [[1, 2]],
        np.ma.array([1, 2], mask=[False, True]),
    ],
)
def test_invalid_observations(bad):
    with pytest.raises(ValueError, match="vector"):
        fit_harmonic(bad)


def test_invalid_settings_and_forecasts():
    with pytest.raises(ValueError, match="trend"):
        harmonic(trend="exponential")
    with pytest.raises(ValueError, match="max_harmonics"):
        harmonic(max_harmonics=True)
    with pytest.raises(ValueError, match="eight"):
        fit_harmonic(np.arange(7))
    fit = fit_harmonic(np.arange(8) * 2e307, trend="linear")
    with pytest.raises(ValueError, match="horizon"):
        fit.predict(0)
    with pytest.raises(ValueError, match="finite"):
        fit.predict(10)


def test_nearly_unobservable_sine_and_duplicate_states():
    """Do not extrapolate from a nearly singular trigonometric design."""
    values = (-1.0) ** np.arange(20)
    almost_two = np.nextafter(2.0, 3.0)
    fit = fit_harmonic(values, (almost_two,), trend="none")
    assert not fit.terms
    # A repeated frequency creates identical state columns for every gain.
    repeated = harmonic_states.Structure("none", ((7, 1 / 7), (14, 2 / 14)))
    assert harmonic_states.solve(values, repeated) is None
