# SPDX-License-Identifier: SUL-1.0
"""Release boundaries and numerical checks for rolling forecast combinations."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _constant(value):
    def predict(history, future, *, freq):
        assert not history.empty and freq == "D"
        return future.iloc[::-1].assign(prediction=value)

    return predict


def _data():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=16),
            "y": np.tile([1.0, 3.0], 8),
        }
    )


_MODELS = {"low": _constant(0.0), "high": _constant(4.0)}


@pytest.fixture(name="run", scope="module")
def _example():
    first = _data().assign(unique_id="first")
    second = first.assign(unique_id="second", y=4 - first.y)
    return forecast.run(
        pd.concat([second, first]), _MODELS, horizon=2, windows=4
    )


def test_blend_learns_different_weights_for_each_series_and_lead(run):
    result = forecast.blend(run, ensemble_size=4)
    assert isinstance(result, forecast.Blend)
    assert result.weights.weight.between(0, 1).all()
    sums = result.weights.groupby(
        ["unique_id", "origin", "horizon"]
    ).weight.sum()
    np.testing.assert_array_equal(sums, 1)
    final = result.weights.query("origin == @result.cutoff and model == 'low'")
    expected = {
        ("first", 1): 0.75,
        ("first", 2): 0.25,
        ("second", 1): 0.25,
        ("second", 2): 0.75,
    }
    assert (
        final.set_index(["unique_id", "horizon"]).weight.to_dict() == expected
    )
    assert result.future.prediction.tolist() == [1, 3, 3, 1]
    assert result.backtest.prediction.tolist() == [2] * 12 + [1, 3, 3, 1]
    scores = result.leaderboard.set_index("model")
    assert scores.mae.to_dict() == {"low": 2.0, "high": 2.0, "blend": 0.75}
    assert "score" in scores and scores.n.eq(16).all()
    assert "lower" not in result.future
    bounds = forecast.intervals(result.backtest, result.future, level=0.5)
    assert bounds.n_calibration.eq(4).all()


@pytest.mark.parametrize("by", [(), ("horizon",), ("unique_id",)])
def test_pooling_merges_groups_before_selection(run, by):
    result = forecast.blend(run, by=by, metric="mae", ensemble_size=4)
    assert result.future.prediction.eq(2).all()
    assert result.weights.weight.eq(0.5).all()
    assert result.weights.n_released.max() == (8 if by else 16)
    pd.testing.assert_frame_equal(result.apply(run.future), result.future)


def test_strict_release_boundary_with_overlapping_horizons():
    data = _data().assign(y=1.0)
    data["available_at"] = data.ds + np.timedelta64(2, "D")

    def combined(frame):
        run = forecast.run(
            frame, _MODELS, horizon=2, windows=5, step=1, level=None
        )
        return forecast.blend(
            run, by=(), min_samples=1, metric="mae", ensemble_size=4
        )

    result = combined(data)
    weights = result.weights[result.weights.model == "low"]
    assert weights.n_released.tolist() == [0, 0, 0, 1, 3, 7]
    assert weights.weight.tolist() == [0.5] * 3 + [0.75] * 3
    assert weights.cold_start.tolist() == [True] * 3 + [False] * 3
    # The penultimate label arrives exactly at cutoff, the last one later.
    data.loc[14:, "y"] = 100_000.0
    changed = combined(data)
    pd.testing.assert_frame_equal(changed.weights, result.weights)
    pd.testing.assert_frame_equal(changed.future, result.future)
    assert changed.backtest.prediction.equals(result.backtest.prediction)
    assert changed.leaderboard.mae.min() > result.leaderboard.mae.max()


def test_merging_runs_aligns_rows_and_freezes_an_independent_snapshot(run):
    def single(name):
        past = run.backtest[run.backtest.model == name]
        future = run.future[run.future.model == name]
        return dataclasses.replace(
            run,
            backtest=past.sample(frac=1, random_state=5),
            future=future.sample(frac=1, random_state=6),
        )

    result = forecast.blend(single("low"), single("high"), metric="mae")
    result.weights["weight"] = 0.0
    pd.testing.assert_frame_equal(
        result.apply(single("high").future, single("low").future), result.future
    )
    pd.testing.assert_frame_equal(
        result.backtest, forecast.blend(run, metric="mae").backtest
    )
    future = run.future.assign(
        ds=run.future.ds + np.timedelta64(1, "D"),
        origin=run.future.origin + np.timedelta64(1, "D"),
        prediction=run.future.prediction + 1,
    )
    assert result.apply(future).prediction.tolist() == [2, 4, 4, 2]


def test_reuse_on_predict_and_reject_unknown_groups_or_earlier_origins():
    data = _data()
    run = forecast.run(data, _MODELS, horizon=1, windows=5)
    result = forecast.blend(run)
    live = forecast.predict(data, _MODELS, horizon=1)
    pd.testing.assert_frame_equal(result.apply(live), result.future)
    with pytest.raises(ValueError, match="No fitted weights"):
        result.apply(forecast.predict(data, _MODELS, horizon=2))
    with pytest.raises(ValueError, match="before their cutoff"):
        result.apply(forecast.predict(data.iloc[:-1], _MODELS, horizon=1))


def test_tie_breaking_subset_and_explicit_selection_of_derived_models(run):
    tied = dataclasses.replace(
        run, backtest=run.backtest.assign(prediction=2.0)
    )
    default = forecast.blend(tied)
    assert default.future.prediction.eq(4).all()
    explicit = forecast.blend(tied, candidates=["ensemble", "high"])
    assert explicit.future.prediction.eq(2).all()
    assert set(explicit.weights.model) == {"ensemble", "high"}


def test_direction_and_custom_ranking_use_the_same_released_rows():
    data = _data().assign(y=11.0 + np.arange(16) * 0.001)
    models = {"near": _constant(10.9), "far": _constant(100.0)}
    run = forecast.run(data, models, horizon=1, windows=5)
    settings = dict(ensemble_size=1, metric="mae")
    assert forecast.blend(run, **settings).future.prediction.item() == 10.9
    chosen = forecast.blend(run, direction=True, **settings)
    assert chosen.future.prediction.item() == 100
    assert "direction_accuracy" in chosen.leaderboard
    penalty = forecast.blend(run, direction_penalty=100, **settings)
    ranking = forecast.Ranking(
        value=0, bias=0, large_errors=0, worst_horizon=0, direction=1
    )
    custom = forecast.blend(run, metric=ranking, ensemble_size=1)
    pd.testing.assert_frame_equal(chosen.weights, custom.weights)
    pd.testing.assert_frame_equal(chosen.weights, penalty.weights)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"by": "horizon"}, "by"),
        ({"by": ["model"]}, "Group by"),
        ({"by": ["horizon", "horizon"]}, "by"),
        ({"min_samples": 0}, "min_samples"),
        ({"ensemble_size": True}, "ensemble_size"),
        ({"metric": "unknown"}, "metric"),
        ({"direction": True}, "direction"),
        ({"candidates": ["low", "missing"]}, "at least two"),
        ({"candidates": ["low"]}, "at least two"),
        ({"candidates": ["low", "low"]}, "candidates"),
    ],
)
def test_invalid_options(run, kwargs, message):
    with pytest.raises(ValueError, match=message):
        forecast.blend(run, **kwargs)


def test_invalid_runs(run):
    with pytest.raises(ValueError, match="Expected Run"):
        forecast.blend(run.backtest)
    with pytest.raises(ValueError, match="distinct candidate"):
        forecast.blend(run, dataclasses.replace(run))
    with pytest.raises(ValueError, match="names differ"):
        forecast.blend(
            dataclasses.replace(
                run, future=run.future[run.future.model == "low"]
            )
        )


@pytest.mark.parametrize(
    "modify, message",
    [
        (lambda f: f.drop(columns="prediction"), "Expected forecast"),
        (lambda f: f.assign(train_end=f.origin), "train_end"),
        (lambda f: f.assign(prediction=np.inf), "finite"),
        (lambda f: f.assign(reference=f.prediction), "reference"),
        (lambda f: f.drop(index=f.index[0]), "complete"),
        (lambda f: pd.concat([f, f]), "Duplicate"),
        (lambda f: f.assign(actual=f.prediction), "outcomes"),
        (
            lambda f: f.assign(
                available_at=f.ds
                + (f.model == "low").astype(int) * np.timedelta64(1, "D")
            ),
            "release times",
        ),
    ],
)
def test_rejects_incompatible_or_invalid_backtests(run, modify, message):
    with pytest.raises(ValueError, match=message):
        forecast.blend(dataclasses.replace(run, backtest=modify(run.backtest)))


def test_rejects_future_origin_mismatch_or_overlap_with_backtest(run):
    frame = run.future.drop(columns="train_end")
    mixed = frame.assign(origin=frame.ds)
    with pytest.raises(ValueError, match="single shared"):
        forecast.blend(dataclasses.replace(run, future=mixed))
    overlaps = frame.assign(origin=run.backtest.ds.max())
    with pytest.raises(ValueError, match="must precede"):
        forecast.blend(dataclasses.replace(run, future=overlaps))
