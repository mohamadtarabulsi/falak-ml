# SPDX-License-Identifier: SUL-1.0
"""Checks first-stage fitting, untouched comparison windows and fresh inputs."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.layered_points import layered_ensemble


def _data():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=30),
            "y": np.tile([0.0, 4.0], 15),
        }
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert not history.empty and freq == "D"
        return future.iloc[::-1].assign(prediction=value)

    return predict


@pytest.fixture(name="run")
def _run():
    return forecast.run(
        _data(),
        {"zero": _constant(0.0), "four": _constant(4.0)},
        horizon=2,
        windows=9,
        level=None,
    )


def test_each_lead_chooses_a_different_candidate(run):
    result = layered_ensemble(run, candidates=["zero", "four"])
    np.testing.assert_array_equal(result.future.prediction, [0.0, 4.0])
    assert result.counts.to_dict("records") == [
        {"horizon": lead, "train": 4, "selection": 3, "test": 2}
        for lead in (1, 2)
    ]
    board = result.leaderboard.set_index("model")
    assert len(board) == 7
    assert (board["n"] == 4).all() and (board.selection_n == 6).all()
    assert board.at["layered", "mae"] == 0.0
    assert board.at["layer1_median", "mae"] == 2.0
    assert board.at["layer1_mean", "mae"] == 2.0
    assert board.at["layer1_ridge", "mae"] == pytest.approx(0.0)
    selected = result.weights.query("stage == 2 and weight > 0")
    assert selected["model"].tolist() == ["zero", "four"]
    assert (selected["weight"] == 1).all()
    pd.testing.assert_frame_equal(
        result.apply(run.future.iloc[::-1]), result.future
    )


def test_second_stage_can_use_the_learned_correction(run):
    shifted = dataclasses.replace(run, backtest=run.backtest.assign(actual=7.0))
    result = layered_ensemble(shifted, by=())
    np.testing.assert_allclose(result.future.prediction, 7.0)
    learned = result.weights.query("stage == 2 and weight > 0")
    assert learned.model.tolist() == ["layer1_ridge"]
    pd.testing.assert_frame_equal(result.apply(run.future), result.future)


def test_mutating_test_outcomes_changes_only_scores(run):
    original = layered_ensemble(run)
    changes = run.backtest.copy()
    changes.loc[changes.origin >= original.test_start, "actual"] = -1000.0
    changed = layered_ensemble(dataclasses.replace(run, backtest=changes))
    pd.testing.assert_frame_equal(original.future, changed.future)
    pd.testing.assert_frame_equal(original.weights, changed.weights)
    pd.testing.assert_frame_equal(
        original.backtest.drop(columns="actual"),
        changed.backtest.drop(columns="actual"),
    )
    assert changed.leaderboard.mae.min() >= 1000.0


def test_late_at_cutoff_purges_the_whole_origin(run):
    initial = layered_ensemble(run)
    rows = run.backtest.copy()
    for start, cutoff in (
        (rows.origin.min(), initial.selection_start),
        (initial.selection_start, initial.test_start),
        (initial.test_start, run.future.origin.min()),
    ):
        affected = (rows.origin == start) & (rows.horizon == 1)
        rows.loc[affected, "available_at"] = cutoff
        rows.loc[affected, "actual"] = 1e9
    result = layered_ensemble(dataclasses.replace(run, backtest=rows))
    assert result.counts.to_dict("records") == [
        {"horizon": lead, "train": 3, "selection": 2, "test": 1}
        for lead in (1, 2)
    ]
    assert result.backtest.origin.nunique() == 1
    assert (result.backtest.actual <= 4.0).all()
    assert (result.leaderboard.mae <= 2.0).all()
    pd.testing.assert_frame_equal(result.future, initial.future)


def test_one_origin_without_any_released_test_rows_is_an_error(run):
    rows = run.backtest.assign(available_at=run.future.origin.max())
    with pytest.raises(ValueError, match="fully released"):
        layered_ensemble(dataclasses.replace(run, backtest=rows))


def test_multiple_runs_ties_and_new_groups(run):
    extra = forecast.run(
        _data(), {"ten": _constant(10.0)}, horizon=2, windows=9
    )
    result = layered_ensemble(
        run, extra, by=("unique_id", "horizon"), direction=True
    )
    assert "miss_rate" in result.leaderboard
    assert "selection_miss_rate" in result.leaderboard
    median = result.backtest.query("model == 'layer1_median'")
    assert (median.prediction == 4.0).all()
    pd.testing.assert_frame_equal(
        result.apply(extra.future, run.future), result.future
    )
    rows = pd.concat((extra.future, run.future), ignore_index=True)
    with pytest.raises(ValueError, match="group"):
        result.apply(rows.assign(unique_id="unseen"))
    with pytest.raises(ValueError, match="cutoff"):
        result.apply(
            rows.assign(
                origin=result.selection_start,
                ds=result.selection_start
                + pd.to_timedelta(rows.horizon - 1, unit="D"),
                train_end=pd.Timestamp("2024-12-31"),
            )
        )


def test_joint_metric_and_prediction_replay(run):
    result = layered_ensemble(run, by=(), metric=forecast.Ranking())
    assert result.leaderboard["model"].nunique() == 7
    pd.testing.assert_frame_equal(result.apply(run.future), result.future)


def test_predictor_with_planned_inputs(run):
    frame = _data().assign(
        cost=np.arange(30, dtype=float), known_at=pd.Timestamp("2024-12-01")
    )
    models = {
        "recursive": forecast.regression(),
        "direct": forecast.regression(strategy="direct"),
    }
    predictor = forecast.Predictor(2, known=("cost",)).fit(
        frame, models=models, windows=8
    )
    live = predictor.make_future_dataframe().assign(
        cost=[30.0, 31.0], known_at=pd.Timestamp("2024-12-01")
    )
    result = layered_ensemble(predictor, future=live)
    forecasts = [predictor.predict(live, model=name) for name in models]
    pd.testing.assert_frame_equal(result.apply(*forecasts), result.future)
    with pytest.raises(ValueError, match="on its own"):
        layered_ensemble(predictor, run)
    with pytest.raises(ValueError, match="two candidates"):
        layered_ensemble(predictor, candidates=["direct"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"selection_windows": 0}, "selection_windows"),
        ({"test_windows": 6}, "earlier training"),
        ({"by": ("actual",)}, "Group by"),
        ({"future": _data()}, "without future"),
        ({"candidates": ("auto", "four")}, "nonreserved"),
        ({"min_samples": 4}, "fully released"),
        ({"ensemble_size": False}, "ensemble_size"),
    ),
)
def test_invalid_options(run, kwargs, message):
    with pytest.raises(ValueError, match=message):
        layered_ensemble(run, **kwargs)


def test_reject_candidate_names_that_collide_with_learner_outputs(run):
    def rename(frame):
        return frame.replace({"model": {"four": "layer1_ridge"}})

    changed = dataclasses.replace(
        run, backtest=rename(run.backtest), future=rename(run.future)
    )
    with pytest.raises(ValueError, match="nonreserved"):
        layered_ensemble(changed)
