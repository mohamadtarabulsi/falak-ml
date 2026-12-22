# SPDX-License-Identifier: SUL-1.0
"""Verify priorities across selection, evaluation and deployment."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=50),
            "y": np.tile([1.0, 3.0], 25),
        }
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert len(history) and freq == "D"
        return future.assign(prediction=value)

    return predict


_MODELS = {"early": _constant(1), "late": _constant(3)}


def _rows():
    return pd.DataFrame(
        {
            "model": "test",
            "actual": [1.0, 5, 7, 10],
            "reference": [2, 2, 6, 6],
            "prediction": [3, 5, 3, 9],
            "lower": [2, 4, np.nan, 9],
            "upper": [4, 6, np.nan, 11],
            "horizon": [1, 2, 1, 2],
        }
    )


def test_weighted_scores_match_repeating_observations():
    """Only rates and averages depend on weight magnitude."""
    rows = _rows()
    weighted = forecast.scores(
        rows, horizon_weight=[1, 3], direction=True, smape=True
    ).iloc[0]
    repeated = rows.iloc[[0, 1, 1, 1, 2, 3, 3, 3]]
    expected = forecast.scores(repeated, direction=True, smape=True).iloc[0]
    assert weighted.n == 4
    assert weighted.n_misses == 2
    assert weighted.n_intervals == 3
    for name in (
        "mae",
        "rmse",
        "wape",
        "bias",
        "smape",
        "direction_accuracy",
        "coverage",
        "mean_width",
        "miss_rate",
    ):
        assert weighted[name] == pytest.approx(expected[name])


def test_excluded_leads_and_overflow():
    """Large valid weights and unrecorded intervals are handled separately."""
    frame = _rows()
    result = forecast.scores(frame, horizon_weight=[0, 1e308], by="horizon")
    assert result.horizon.tolist() == [2]
    assert result.n.item() == 2
    assert result.mae.item() == pytest.approx(0.5)
    assert result.coverage.item() == 1


@pytest.mark.parametrize(
    "weights",
    [[], [-1, 1], [0, 0], [1, np.nan], [1, True], [np.inf, 2], [[1]], 2, [1]],
)
def test_invalid_policies(weights):
    """Reject invalid weights before fitting the first estimator."""
    with pytest.raises(ValueError):
        forecast.Predictor(2, horizon_weight=weights)


@pytest.mark.parametrize(
    "frame",
    [
        _rows().drop(columns="horizon"),
        _rows().assign(horizon=0),
        _rows().assign(horizon=1.5),
        _rows().assign(horizon=2),
        _rows().assign(horizon=3),
    ],
)
def test_unusable_forecast_grid(frame):
    with pytest.raises(ValueError, match="horizon"):
        forecast.scores(frame, horizon_weight=[1, 0])


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"metric": "balanced"},
        {"direction": True},
        {"direction_penalty": 1},
        {"metric": "smape"},
    ],
)
@pytest.mark.parametrize("weights,best", [((1, 0), "early"), ((0, 1), "late")])
def test_selection_uses_priorities_but_forecasts_every_lead(
    options, weights, best
):
    """A different constant is optimal at each of the two forecast leads."""
    args = dict(
        horizon=2, windows=4, holdout=3, horizon_weight=weights, **options
    )
    result = forecast.auto_forecast(_series(), _MODELS, ensemble_size=1, **args)
    assert result.weights == {best: 1.0}
    assert result.future.horizon.tolist() == [1, 2]
    assert len(result.backtest) == 6
    tuned = forecast.tune(_series(), _MODELS, **args)
    assert list(tuned.best) == [best]
    assert len(tuned.predictions) == 6
    for scores in (tuned.holdout, result.holdout):
        assert scores.n.item() == 3
        assert scores.mae.item() == 0


def test_balanced_ranking_respects_priorities_including_intervals():
    rows = forecast.backtest(_series(), _MODELS, horizon=2, windows=3)
    rows = rows.assign(lower=rows.prediction, upper=rows.prediction)
    for weights, winner in [((1, 9), "late"), ((9, 1), "early")]:
        ranking = forecast.rank(
            rows, horizon_weight=weights, level=0.8, interval_weight=0.5
        )
        assert ranking.model.iloc[0] == winner
        assert ranking.mae.iloc[0] == pytest.approx(0.2)


def test_predictor_retains_policy_and_full_grid(tmp_path):
    train = _series()
    options = dict(horizon_weight=[1, 0], metric="balanced")
    predictor = forecast.Predictor(2, **options)
    predictor.fit(train, windows=3)
    expected = predictor.leaderboard()
    assert expected.n.eq(3).all()
    assert set(predictor.validation_predictions().horizon) == {1, 2}
    path = tmp_path / "saved"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.leaderboard(), expected)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())
