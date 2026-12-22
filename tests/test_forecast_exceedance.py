# SPDX-License-Identifier: SUL-1.0
"""Threshold decisions from empirical forecast samples."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _draws():
    """Two series with probabilities .75, .5, .25 and 0 above capacity."""
    origin = pd.Timestamp("2026-01-01")
    dates = pd.date_range(origin, periods=2).repeat(2)[[0, 2, 1, 3]]
    frame = pd.DataFrame(
        {
            "model": "capacity",
            "unique_id": ["A", "A", "B", "B"],
            "origin": origin,
            "horizon": [1, 2, 1, 2],
            "ds": dates,
            "available_at": dates + pd.Timedelta(hours=12),
            "actual": [11, 10, 8, 4],
        }
    )
    values = [[10, 9, 4, 2], [11, 10, 4, 3], [12, 11, 5, 4], [13, 12, 6, 5]]
    return pd.concat(
        [frame.assign(prediction=v, sample=i) for i, v in enumerate(values)]
    )


_CAPACITY = {"A": 10, "B": 5}


def test_decisions_include_probability_ties_but_not_threshold_ties():
    """One empirical forecast in each cell of a binary confusion matrix."""
    rows = forecast.exceedance_probabilities(_draws(), _CAPACITY)
    assert rows.probability.tolist() == [0.75, 0.5, 0.25, 0]
    assert rows.alarm.tolist() == [True, True, False, False]
    assert rows.event.tolist() == [True, False, True, False]
    score = forecast.exceedance_scores(_draws(), _CAPACITY).iloc[0]
    assert [score.tp, score.fp, score.fn, score.tn] == [1] * 4
    assert score.mean_cost == 0.5
    assert score.mean_probability == 0.375
    assert score.brier == (0.25**2 + 0.5**2 + 0.75**2) / 4


def test_weighted_binary_scores_and_asymmetric_costs():
    """Expected loss minimization differs from a fixed probability policy."""
    policy = {
        "series_weight": {"A": 1, "B": 2},
        "horizon_weight": (1, 3),
        "miss_cost": 3,
    }
    # Priorities in ID and lead order are 1, 3, 2, 6.
    score = forecast.exceedance_scores(_draws(), _CAPACITY, **policy).iloc[0]
    assert [score.tp, score.fp, score.fn, score.tn] == [2, 1, 0, 1]
    assert score.cutoff == 0.25
    assert score.precision == 0.5
    assert score.recall == 1
    assert score.false_positive_rate == pytest.approx(3 / 9)
    assert score.alarm_rate == 0.5
    assert score.event_rate == 0.25
    assert score.mean_cost == 0.25
    expected = (0.25**2 + 3 * 0.5**2 + 2 * 0.75**2) / 12
    assert score.brier == pytest.approx(expected)

    override = forecast.exceedance_scores(
        _draws(), _CAPACITY, cutoff=0.6, **policy
    ).iloc[0]
    assert override.cutoff == 0.6 and override.precision == 1
    assert override.mean_cost == 0.5
    assert override.recall == pytest.approx(1 / 3)
    assert override.brier == score.brier


def test_exact_release_and_no_events():
    """Exclude unreleased series while keeping their threshold policy."""
    frame = _draws()
    frame.loc[frame.unique_id == "B", "available_at"] += pd.Timedelta(days=3)
    cutoff = frame.available_at.iloc[1]
    frame.loc[frame.available_at >= cutoff, "actual"] = np.nan
    result = forecast.exceedance_scores(
        frame, _CAPACITY, as_of=cutoff, by=("unique_id",)
    )
    assert result.unique_id.tolist() == ["A"]
    assert result.n.tolist() == [1]
    assert np.isnan(result.false_positive_rate.iloc[0])
    absent = forecast.exceedance_scores(frame, 999, as_of=cutoff).iloc[0]
    assert np.isnan(absent.precision) and np.isnan(absent.recall)
    assert absent.brier == 0 and absent.tn == 1


def test_live_and_historical_kalman_samples():
    """Check the exact event definition against a real sampled model."""
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2026-03-01", periods=10),
            "y": [4, 3, 8, 6, 9, 13, 11, 10, 13, 18],
        }
    )
    model = {"trend": forecast.kalman_samples(seed=23, num_samples=19)}
    future = forecast.probabilistic(data, model, horizon=2)
    alarms = forecast.exceedance_probabilities(future, 14, miss_cost=4)
    assert "event" not in alarms
    assert alarms.cutoff.tolist() == [0.2, 0.2]
    expected = future.prediction.gt(14).groupby(future.horizon).mean()
    np.testing.assert_allclose(alarms.probability, expected)
    past = forecast.probabilistic(data, model, horizon=2, windows=2)
    result = forecast.exceedance_scores(past, 14, by=("horizon",))
    expected = (
        past.prediction.gt(14)
        .groupby([past.horizon, past.origin])
        .mean()
        .groupby(level=0)
        .mean()
    )
    np.testing.assert_allclose(result.mean_probability, expected)
    assert result.n.tolist() == [2, 2]


def test_multi_model_pairing_and_schedule():
    """Permit different ensemble sizes but keep the same targets."""
    frame = _draws()
    pair = frame.loc[frame["sample"] < 2].assign(model="pair")
    scores = forecast.exceedance_scores(pd.concat([frame, pair]), _CAPACITY)
    assert scores.n.tolist() == [4, 4]
    assert scores.mean_probability.tolist() == [0.375, 0.125]
    with pytest.raises(ValueError, match="actual"):
        forecast.exceedance_scores(
            pd.concat([frame, pair.assign(actual=42)]), _CAPACITY
        )
    with pytest.raises(ValueError, match="same series"):
        forecast.exceedance_scores(
            pd.concat([frame, pair[pair.horizon == 1]]), _CAPACITY
        )


@pytest.mark.parametrize(
    "options",
    [
        {"false_alarm_cost": 0},
        {"miss_cost": -1},
        {"false_alarm_cost": 1e30},
        {"miss_cost": np.nan},
        {"cutoff": -0.1},
        {"cutoff": True},
        {"cutoff": 1.1},
    ],
)
def test_invalid_alarm_policy(options):
    """Reject undefined costs and thresholds outside the probability scale."""
    with pytest.raises(ValueError):
        forecast.exceedance_probabilities(_draws(), 0, **options)


def test_incomplete_samples_and_invalid_thresholds():
    """Only complete empirical distributions support exceedance counting."""
    frame = _draws()
    for threshold in (None, {}, {"A": 10, "B": np.inf}, [0], True):
        with pytest.raises(ValueError):
            forecast.exceedance_scores(frame, threshold)
    for source in (
        frame.drop(columns="sample"),
        frame.iloc[1:],
        frame.assign(fold_origin=frame.origin),
        frame.assign(train_end=frame.origin),
    ):
        with pytest.raises(ValueError):
            forecast.exceedance_probabilities(source, 0)
