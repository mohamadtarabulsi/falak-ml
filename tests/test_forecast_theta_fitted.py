# SPDX-License-Identifier: SUL-1.0
"""Checks fitted-error selection and in-sample FourTheta diagnostics."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(values):
    return pd.DataFrame(
        dict(
            unique_id="a",
            ds=pd.date_range("2025-01-01", periods=len(values)),
            y=values,
        )
    )


def _window(frame, horizon=2):
    panel = forecast.prepare(frame, freq="D")
    return panel.window(panel.next_date, horizon, include_releases=True)


def _fitted(values, theta, trend, blend):
    """Computes reference values at a unit smoothing rate."""
    time = np.arange(len(values))
    target = values if trend == "linear" else np.log(values)
    line = np.polyval(np.polyfit(time, target, 1), time)
    if trend == "exponential":
        line = np.exp(line)
    if theta == 0:
        return line
    previous = np.maximum(0, time - 1)
    if blend == "multiplicative":
        second = values**theta * line ** (1 - theta)
        return second[previous] ** (1 / theta) * line ** (1 - 1 / theta)
    second = theta * values + (1 - theta) * line
    return (second[previous] + (theta - 1) * line) / theta


@pytest.mark.parametrize("metric", ["mae", "rmse"])
@pytest.mark.parametrize("normalize", [True, False])
def test_every_fit_agrees_with_direct_calculation(metric, normalize):
    """Scores all blends using closed-form fits for a unit smoothing rate."""
    values = np.array([15, 21, 17, 20, 22, 24, 23, 19], dtype=float)
    history, future = _window(_data(values))
    model = forecast.select_four_theta(
        thetas=(0, 1, 2, 3),
        period=1,
        windows="fitted",
        metric=metric,
        normalize=normalize,
        alpha=1,
    )
    scores = model.scores(history, future, freq="D")
    assert len(scores) == 11
    assert scores.score.is_monotonic_increasing
    for row in scores.itertuples():
        fitted = _fitted(values, row.theta, row.trend, row.combination)
        errors = values - fitted
        expected = (
            np.abs(errors).mean()
            if metric == "mae"
            else np.sqrt(errors @ errors / len(errors))
        )
        assert row.score == pytest.approx(expected)
        if row.rank == 1:
            result = model.fitted_values(history, future, freq="D")
            np.testing.assert_allclose(result.fitted, fitted)
            np.testing.assert_allclose(result.residual, errors, atol=1e-12)
            fixed = forecast.four_theta(
                theta=row.theta,
                trend=row.trend,
                combination=row.combination,
                period=1,
                alpha=1,
                normalize=normalize,
            )
            pd.testing.assert_frame_equal(
                model(history, future, freq="D"),
                fixed(history, future, freq="D"),
            )


def test_estimated_smoothing_against_reference_search():
    """Matches fitted MAEs from Darts 0.48.1 with its estimated SES levels."""
    rng = np.random.default_rng(182)
    values = 20 + 0.6 * np.arange(64) + rng.normal(size=64)
    model = forecast.select_four_theta(period=1, windows="fitted")
    history, future = _window(_data(values), horizon=5)
    scores = model.scores(history, future, freq="D")
    # Same equations, different optimizers for smoothing and initial level.
    np.testing.assert_allclose(
        scores.score,
        [
            0.99161922,
            0.99630969,
            0.99975101,
            1.00306900,
            1.02545933,
            1.02585399,
            1.02871027,
            1.02908898,
            1.16432311,
        ],
        atol=2e-6,
        rtol=0,
    )
    winner = scores.iloc[0]
    assert (winner.theta, winner.trend, winner.combination) == (
        3,
        "linear",
        "additive",
    )
    fit = model.fitted_values(history, future, freq="D")
    assert fit.residual.abs().mean() == pytest.approx(winner.score)


@pytest.mark.parametrize("windows", ["fitted", 2])
def test_phase_and_panel_order(windows):
    """Restores the original seasonal phase and units on interleaved series."""
    frame = _data(np.resize([-7, 2, 5], 17))
    other = frame.assign(unique_id="b", y=12.0)
    history, future = _window(pd.concat([frame, other], ignore_index=True))
    history["available_at"] = history.attrs.pop("forecast_releases")
    history = history.sample(frac=1, random_state=9)
    model = forecast.select_four_theta(period=3, windows=windows, thetas=(1,))
    result = model.fitted_values(history, future, freq="D")
    assert list(result) == ["unique_id", "ds", "actual", "fitted", "residual"]
    expected = history.reset_index(drop=True)
    pd.testing.assert_frame_equal(
        result[["unique_id", "ds"]], expected[["unique_id", "ds"]]
    )
    np.testing.assert_array_equal(result.actual, expected.y)
    np.testing.assert_allclose(result.fitted, expected.y)
    np.testing.assert_allclose(result.residual, 0, atol=1e-12)
    predicted = model(history, future, freq="D")
    np.testing.assert_allclose(predicted.prediction, [5, -7, 12, 12])


def test_no_fictitious_holdout_or_early_release():
    """Even short histories must contain only released observations."""
    history, future = _window(_data([-2.0, 0.0, 4.0]), horizon=6)
    model = forecast.select_four_theta(
        thetas=(1,), period=1, windows="fitted", alpha=0
    )
    fit = model.fitted_values(history, future, freq="D")
    np.testing.assert_allclose(fit.fitted, history.y.mean())
    history.attrs["forecast_releases"] = [*history.ds[:2], future.ds.iloc[0]]
    for method in (model, model.scores, model.fitted_values):
        with pytest.raises(ValueError, match="release dates"):
            method(history, future, freq="D")


def test_short_series_predictor_round_trip(tmp_path):
    """Automatic outer folds can start with one released row."""
    frame = _data([3, -1, 0, 2, 5, 1, -2, 4])
    model = forecast.select_four_theta(period=1, windows="fitted")
    predictor = forecast.Predictor(3).fit(
        frame, {"search": model}, windows="auto"
    )
    predictor.save(tmp_path / "model")
    restored = forecast.Predictor.load(tmp_path / "model")
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())


def test_rejects_ambiguous_windows():
    with pytest.raises(ValueError, match="step"):
        forecast.select_four_theta(windows="fitted", step=1)
    with pytest.raises(ValueError, match="windows"):
        forecast.select_four_theta(windows="auto")
