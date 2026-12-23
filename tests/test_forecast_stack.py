# SPDX-License-Identifier: SUL-1.0
"""Checks fitted forecasts, strict release boundaries and matched grids."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from sklearn import dummy
from sklearn import linear_model

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=16),
            "y": np.tile([1.0, 3.0], 8),
        }
    )


def _model(value, *, quantiles=False):
    def predict(history, future, *, freq):
        assert not history.empty and freq == "D"
        points = future.iloc[::-1].assign(prediction=value)
        if quantiles:
            return pd.concat(
                [points.assign(quantile=q) for q in (0.9, 0.5, 0.1)]
            )
        return points

    return predict


_POINTS = {"low": _model(0.0), "high": _model(4.0)}
_QUANTILES = {
    "low": _model(0.0, quantiles=True),
    "high": _model(4.0, quantiles=True),
}


@pytest.fixture(name="run", scope="module")
def _example_run():
    return forecast.run(_data(), _POINTS, horizon=2, windows=4, level=None)


def _quantiles(data, **options):
    return (
        forecast.probabilistic(data, _QUANTILES, horizon=2, **options),
        forecast.probabilistic(data, _QUANTILES, horizon=2),
    )


@pytest.fixture(name="panel", scope="module")
def _example_panel():
    return _quantiles(_data(), windows=4)


def test_point_cold_start_per_lead_and_full_rolling_scores(run):
    result = forecast.stack(run, min_samples=2, tested=False)
    assert isinstance(result, forecast.Stack)
    assert result.backtest.prediction.tolist() == [2] * 4 + [1, 3] * 2
    assert result.future.prediction.tolist() == [1, 3]
    assert result.fits.n_released.tolist() == list(range(5)) * 2
    assert result.fits.cold_start.tolist() == ([True] * 2 + [False] * 3) * 2
    board = result.leaderboard.set_index("model")
    assert board.mae.to_dict() == {"high": 2.0, "low": 2.0, "stack": 0.5}
    assert board.n.eq(8).all()
    assert "direction_accuracy" in board
    pd.testing.assert_frame_equal(result.future, result.apply(run.future))


def test_stack_learns_reference_relative_features_from_separate_runs():
    def single(name):
        return forecast.run(
            _data(), {name: _POINTS[name]}, horizon=1, windows=8, level=None
        )

    low, high = single("low"), single("high")
    estimator = linear_model.LinearRegression()
    result = forecast.stack(
        high,
        low,
        estimator=estimator,
        min_samples=2,
        candidates=["low", "high"],
        tested=False,
    )
    # Identical raw predictions. Only the reference distinguishes 1 from 3.
    np.testing.assert_allclose(
        result.backtest.prediction, [2, 2, 1, 3, 1, 3, 1, 3]
    )
    np.testing.assert_allclose(result.future.prediction, [1.0])
    assert not hasattr(estimator, "coef_")
    pd.testing.assert_frame_equal(
        result.apply(low.future, high.future), result.future
    )
    future = forecast.predict(_data().assign(y=1.0), _POINTS, horizon=1)
    np.testing.assert_allclose(result.apply(future).prediction, [3.0])


def test_point_correction_can_exceed_candidate_range():
    run = forecast.run(
        _data().assign(y=7.0), _POINTS, horizon=1, windows=8, level=None
    )
    result = forecast.stack(run, tested=False)
    assert result.backtest.prediction.eq(2.0).all()
    assert result.future.prediction.tolist() == [7.0]


@pytest.mark.parametrize("quantiles", [False, True])
def test_strict_publication_cutoff_with_overlapping_targets(quantiles):
    def combine(data):
        if quantiles:
            return forecast.quantile_ensemble(
                *_quantiles(data, windows=5, step=1), by=(), min_samples=1
            )
        run = forecast.run(
            data, _POINTS, horizon=2, windows=5, step=1, level=None
        )
        return forecast.stack(run, by=(), min_samples=1)

    data = _data().assign(y=1.0)
    data["available_at"] = data.ds + np.timedelta64(2, "D")
    result = combine(data)
    fits = result.fits.drop_duplicates("origin")
    assert fits.n_released.tolist() == [0, 0, 0, 1, 3, 7]
    assert fits.cold_start.tolist() == [True] * 3 + [False] * 3
    assert result.future.prediction.eq(1.0).all()
    # These outcomes arrive exactly at the live cutoff and a day later.
    data.loc[14:, "y"] = 100_000.0
    changed = combine(data)
    pd.testing.assert_frame_equal(changed.fits, result.fits)
    pd.testing.assert_frame_equal(changed.future, result.future)
    assert changed.backtest.prediction.equals(result.backtest.prediction)
    assert not changed.leaderboard.equals(result.leaderboard)


def test_quantile_weights_cold_start_counts_and_model_order(panel):
    past, live = panel
    result = forecast.quantile_ensemble(
        past.sample(frac=1, random_state=1),
        live.iloc[::-1],
        min_samples=2,
        candidates=["low", "high"],
    )
    assert result.future.prediction.tolist() == [1.0] * 3 + [3.0] * 3
    rows = result.fits.query("origin == @result.cutoff")
    assert rows.n_released.eq(4).all()
    assert rows.weight.tolist() == [0.75, 0.25, 0.25, 0.75]
    assert result.fits.query("cold_start").weight.eq(0.5).all()
    scores = result.leaderboard.query("model == 'quantile_ensemble'")
    assert scores.pinball.eq(0.25).all()
    assert scores.n.eq(8).all() and scores.coverage.eq(0.75).all()
    result.fits["weight"] = 0.0
    pd.testing.assert_frame_equal(result.future, result.apply(live))


def test_quantile_fit_minimizes_joint_pinball_loss(panel):
    def reshape(rows):
        pairs = {"low": (0.0, 2.0), "high": (2.0, 10.0)}
        selected = rows[rows["quantile"] != 0.5].copy()
        selected["quantile"] = selected["quantile"].map({0.1: 0.2, 0.9: 0.8})
        selected["prediction"] = [
            pairs[name][int(level > 0.5)]
            for name, level in zip(selected.model, selected["quantile"])
        ]
        return selected

    past, live = [reshape(frame) for frame in panel]
    past["actual"] = past.origin.map(
        dict(zip(sorted(past.origin.unique()), [0, 4, 6, 8]))
    )
    result = forecast.quantile_ensemble(past, live, min_samples=4)
    # The shared upper-model weight w gives quantiles (2w, 2 + 8w).
    # Total pinball slope changes from negative to positive at 2 + 8w = 8.
    final = result.fits.query("origin == @result.cutoff and model == 'high'")
    np.testing.assert_allclose(final.weight, 0.75)
    np.testing.assert_allclose(result.future.prediction, [1.5, 8.0] * 2)
    assert np.all(
        np.diff(result.future.prediction.to_numpy().reshape(-1, 2)) >= 0
    )


def test_identical_quantile_predictions_keep_uniform_weights(panel):
    past, live = panel
    result = forecast.quantile_ensemble(
        past.assign(prediction=1.0), live, min_samples=2
    )
    assert result.fits.weight.eq(0.5).all()
    assert result.future.prediction.eq(2).all()


def test_point_apply_requires_known_group_and_cutoff(run):
    result = forecast.stack(run, by=("unique_id", "horizon"))
    with pytest.raises(ValueError, match="No fitted learner"):
        result.apply(run.future.assign(unique_id="other"))
    with pytest.raises(ValueError, match="before its cutoff"):
        result.apply(forecast.predict(_data().iloc[:-1], _POINTS, horizon=2))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"by": ["model"]}, "Group by"),
        ({"min_samples": 0}, "min_samples"),
        ({"candidates": ["low"]}, "at least two"),
        ({"estimator": dummy.DummyClassifier()}, "regressor"),
    ],
)
def test_invalid_stack_settings(run, kwargs, message):
    with pytest.raises(ValueError, match=message):
        forecast.stack(run, **kwargs)


def test_invalid_point_inputs(run):
    with pytest.raises(ValueError, match="Run results"):
        forecast.stack(run.backtest)
    with pytest.raises(ValueError, match="distinct candidate"):
        forecast.stack(run, dataclasses.replace(run))
    with pytest.raises(ValueError, match="complete"):
        forecast.stack(dataclasses.replace(run, backtest=run.backtest.iloc[1:]))
    with pytest.raises(ValueError, match="Reserved"):
        forecast.stack(
            dataclasses.replace(
                run,
                backtest=run.backtest.replace({"low": "stack"}),
                future=run.future.replace({"low": "stack"}),
            )
        )


def test_invalid_quantile_inputs(panel):
    past, live = panel
    with pytest.raises(ValueError, match="historical"):
        forecast.quantile_ensemble(None, live)
    with pytest.raises(ValueError, match="named quantile"):
        forecast.quantile_ensemble(past.drop(columns="quantile"), live)
    with pytest.raises(ValueError, match="complete"):
        forecast.quantile_ensemble(past.iloc[1:], live)
    with pytest.raises(ValueError, match="same quantile levels"):
        forecast.quantile_ensemble(past, live[live["quantile"] != 0.5])
    with pytest.raises(ValueError, match="metadata"):
        forecast.quantile_ensemble(
            past.assign(actual=past.actual + past["quantile"]), live
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        forecast.quantile_ensemble(
            past, live.assign(prediction=-live["quantile"])
        )


def test_quantile_apply_requires_one_matching_frame(panel):
    result = forecast.quantile_ensemble(*panel)
    _, live = panel
    with pytest.raises(ValueError, match="one frame"):
        result.apply(live, live)
    with pytest.raises(ValueError, match="fitted quantile levels"):
        result.apply(live[live["quantile"] != 0.5])


def test_quantile_solver_failure_is_visible(monkeypatch, panel):
    def failed(**kwargs):
        assert kwargs["method"] == "highs"
        return optimize.OptimizeResult(success=False, message="stopped")

    monkeypatch.setattr(optimize, "linprog", failed)
    with pytest.raises(ValueError, match="optimization failed: stopped"):
        forecast.quantile_ensemble(*panel, min_samples=1)


def test_point_numeric_overflow_during_fit_and_prediction(run):
    def extreme(frame):
        return frame.assign(prediction=1e308, reference=-1e308)

    with pytest.raises(ValueError, match="training exceeds"):
        forecast.stack(
            dataclasses.replace(run, backtest=extreme(run.backtest)),
            min_samples=1,
        )
    result = forecast.stack(run, min_samples=1)
    with pytest.raises(ValueError, match="prediction exceeds"):
        result.apply(extreme(run.future))


def test_separate_series_learn_their_own_correction():
    frame = pd.concat(
        [
            _data().assign(unique_id=name, y=y)
            for name, y in (("east", 7.0), ("west", 1.0))
        ],
        ignore_index=True,
    )
    run = forecast.run(frame, _POINTS, horizon=2, windows=4, level=None)
    result = forecast.stack(run, by=("unique_id", "horizon"), min_samples=2)
    assert result.future.groupby("unique_id").prediction.mean().to_dict() == {
        "east": 7.0,
        "west": 1.0,
    }
    pd.testing.assert_frame_equal(result.future, result.apply(run.future))
