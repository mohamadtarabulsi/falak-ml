# SPDX-License-Identifier: SUL-1.0
"""Validation error scales for historical, live and cold-start forecasts."""

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _inputs():
    """Two validated items, a new short series and a single observation."""
    days = pd.date_range("2025-01-01", periods=6)
    history = pd.DataFrame(
        {
            "unique_id": ["a", "b"],
            "ds": days[0],
            "origin": days[0],
            "available_at": days[0],
            "model": "model",
            "horizon": 1,
            "prediction": 0.0,
            "actual": [2.0, 3.0],
        }
    )
    targets = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c", "d"], 3),
            "ds": np.tile(days[3:], 4),
            "origin": days[3],
            "model": "model",
            "horizon": np.tile([1, 2, 3], 4),
            "prediction": np.repeat([3.0, 8.0, 14.0, 17.0], 3),
        }
    )
    past = pd.DataFrame(
        {
            "unique_id": ["c", "c", "c", "d"],
            "ds": days[[0, 1, 2, 2]],
            "y": [1, 4, 5, 5],
        }
    )
    return history, targets, past


def test_reference_and_cold_start():
    history, targets, past = _inputs()
    result = forecast.gaussian_quantiles(history, targets, past=past)
    scale = np.repeat([2, 3, np.sqrt(5), 1], 3) * np.sqrt(targets["horizon"])
    left, right = NormalDist().inv_cdf(0.05), NormalDist().inv_cdf(0.95)
    expected = targets["prediction"].to_numpy()[:, None] + np.outer(
        scale, [left, 0, right]
    )
    np.testing.assert_allclose(
        result.prediction.to_numpy().reshape(-1, 3), expected
    )
    np.testing.assert_allclose(result.scale, np.repeat(scale, 3))
    assert (
        result.scale_source.tolist()
        == ["validation"] * 18 + ["differences"] * 9 + ["unit"] * 9
    )
    assert result.n_calibration.tolist() == [1] * 18 + [0] * 18
    assert (result.calibration_end < result.origin).all()


def test_release_order_and_model_isolation():
    history, targets, _ = _inputs()
    day = pd.Timedelta(1, "D")
    row = history.iloc[:1]
    origin = targets.origin.iloc[0]
    delayed = row.assign(available_at=origin, actual=1e75)
    early = row.assign(
        actual=6.0,
        ds=origin - day,
        available_at=origin - day,
        horizon=2,
    )
    another = early.assign(model="other", prediction=-50.0)
    recent = row.assign(
        origin=origin - day * 2,
        actual=4.0,
        ds=origin - day * 2,
        available_at=origin - day * 2,
    )
    errors = pd.concat([delayed, early, another, recent])
    live = targets.iloc[:1].assign(bridge=3)
    combined = pd.concat([live, live.assign(model="other")])
    out = forecast.gaussian_quantiles(errors, combined, quantiles=(0.9, 0.1))
    np.testing.assert_allclose(out.residual_scale, [np.sqrt(26)] * 2 + [56] * 2)
    np.testing.assert_allclose(out.scale, out.residual_scale * 2)
    assert out.n_calibration.tolist() == [2, 2, 1, 1]
    assert out["quantile"].tolist() == [0.9, 0.1] * 2
    assert (out.calibration_end == origin - day).all()
    later = live.assign(origin=origin + day, ds=origin + day)
    after = forecast.gaussian_quantiles(errors, later)
    assert after.n_calibration.eq(3).all()
    assert after.scale.gt(1e75).all()


def test_backtest_scores_without_future_errors():
    data = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=45), "y": np.arange(45) % 7}
    )
    run = forecast.run(
        data, {"ridge": forecast.regression()}, horizon=2, windows=3
    )
    replay = forecast.gaussian_quantiles(run.backtest, min_count=2)
    assert replay.n_calibration.min() == 2
    assert (replay.calibration_end < replay.origin).all()
    assert "lower" not in replay and "upper" not in replay
    assert not forecast.distribution_scores(replay).empty
    future = forecast.gaussian_quantiles(run.backtest, run.future)
    assert future.n_calibration.eq(6).all()
    medians = future.loc[future["quantile"] == 0.5]
    np.testing.assert_allclose(medians.prediction, run.future.prediction)
    np.testing.assert_allclose(medians.raw_prediction, run.future.prediction)


@pytest.mark.parametrize(
    "invalid",
    [
        {"sample": 1},
        {"quantile": 0.5},
        {"bridge": -1},
        {"bridge": 1.0},
        {"model": "unknown"},
        {"prediction": np.inf},
        {"train_end": pd.Timestamp("2025-01-04")},
        {"unique_id": "absent"},
    ],
)
def test_rejects_invalid_targets(invalid):
    history, targets, past = _inputs()
    with pytest.raises(ValueError):
        forecast.gaussian_quantiles(
            history, targets.assign(**invalid), past=past
        )


@pytest.mark.parametrize(
    "options",
    [{"quantiles": None}, {"quantiles": (0.5, 0.5)}, {"min_count": 2}],
)
def test_rejects_invalid_grid_or_insufficient_validation(options):
    history, targets, past = _inputs()
    with pytest.raises(ValueError):
        forecast.gaussian_quantiles(history, targets, past=past, **options)


def test_require_prior_validation_or_explicit_history():
    history, targets, past = _inputs()
    with pytest.raises(ValueError, match="Insufficient"):
        forecast.gaussian_quantiles(history)
    with pytest.raises(ValueError, match="Insufficient"):
        forecast.gaussian_quantiles(history, targets)
    with pytest.raises(ValueError, match="explicit"):
        forecast.gaussian_quantiles(history, past=past)
    late = past.assign(available_at=targets.origin.iloc[0])
    with pytest.raises(ValueError, match="released"):
        forecast.gaussian_quantiles(history, targets, past=late)


def test_finite_scale_stability_and_overflow():
    history, targets, _ = _inputs()
    history = history.assign(actual=1e300)
    live = targets.iloc[:1]
    result = forecast.gaussian_quantiles(history, live)
    assert result.scale.eq(1e300).all()
    with pytest.raises(ValueError, match="range"):
        forecast.gaussian_quantiles(history.assign(actual=1.5e308), live)
