# SPDX-License-Identifier: SUL-1.0
"""Chronological model search with overlapping leads and delayed labels."""

import sys

import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2024-02-01", periods=50), "y": range(50)}
    )


def _constant(value, calls):
    def predict(history, future, *, freq):
        assert freq == "D"
        calls.append(history.ds.max())
        return future.assign(prediction=value)

    return predict


def test_holdout_never_evaluates_loser():
    loser = []
    winner = []
    models = {"first": _constant(49, loser), "second": _constant(44, winner)}
    data = _data()
    result = forecast.tune(data, models, horizon=1, windows=5, holdout=3)
    assert result.best_model == "second"
    assert result.cutoff == data.ds.iloc[47]
    assert result.holdout.mae.item() == pytest.approx(4)
    assert result.holdout.model.item() == "second"
    assert result.validation.n.tolist() == [5, 5]
    assert len(loser) == 5
    assert len(winner) == 8
    assert (
        forecast.predict(data, result.best, horizon=1).prediction.item() == 44
    )

    data.loc[47:, "y"] = -100
    changed = forecast.tune(data, models, horizon=1, windows=5, holdout=3)
    assert changed.best_model == result.best_model
    pd.testing.assert_frame_equal(result.validation, changed.validation)
    assert changed.holdout.mae.item() == pytest.approx(144)


def test_overlapping_horizons_and_late_labels():
    data = _data()
    data["available_at"] = pd.date_range("2024-02-02", periods=50)
    models = {"z": _constant(60, []), "a": _constant(60, [])}
    result = forecast.tune(
        data, models, horizon=3, step=1, windows=4, holdout=2
    )
    assert result.cutoff == data.ds.iloc[46]
    assert result.best_model == "z"
    # Available leads by validation origin are 3, 2, 1, 0.
    assert result.validation.n.tolist() == [6, 6]
    assert result.predictions.origin.min() == result.cutoff
    assert result.holdout.n.item() == 6
    data.loc[45:, "y"] = -999
    changed = forecast.tune(
        data, models, horizon=3, step=1, windows=4, holdout=2
    )
    pd.testing.assert_frame_equal(result.validation, changed.validation)


def test_series_with_different_starts():
    """Names the search that accepts them, but not for a missing date."""
    pytest.importorskip("optuna")
    whole = _data().assign(unique_id="a")
    late = whole.iloc[8:].assign(unique_id="b")
    models = {"naive": forecast.model("naive")}
    advice = "tune_predictor searches series that start on different dates"

    def tune(second):
        data = pd.concat([whole, second])
        return forecast.tune(data, models, horizon=1, windows=5, holdout=3)

    with pytest.raises(ValueError, match="same dense calendar at D.*" + advice):
        tune(late)
    result = forecast.tune_predictor(
        pd.concat([whole, late]),
        forecast.Predictor(1),
        suggest=lambda _: forecast.model("ridge"),
        trials=1,
        windows=5,
    )
    assert set(result.predictor.predict()["unique_id"]) == {"a", "b"}
    with pytest.raises(ValueError, match="same dense calendar") as caught:
        tune(late.drop(index=20))
    assert "tune_predictor" not in str(caught.value)
    tune(whole.assign(unique_id="b"))


def test_direction_and_grid():
    models = forecast.grid(_constant, value=[44, 80], calls=[[]])
    assert list(models) == ["trial-1", "trial-2"]
    args = dict(horizon=1, windows=3, holdout=2)
    magnitude = forecast.tune(_data(), models, **args)
    moves = forecast.tune(_data(), models, direction=True, **args)
    assert magnitude.best_model == "trial-1"
    assert moves.best_model == "trial-2"
    assert moves.holdout.miss_rate.item() == 0


@pytest.mark.parametrize("direction", [True, False])
def test_defaults(direction):
    result = forecast.tune(
        _data(), horizon=1, windows=2, holdout=1, direction=direction
    )
    assert ("classifier" in set(result.validation.model)) == direction


@pytest.mark.parametrize("parameter", ["holdout", "windows", "horizon", "step"])
def test_invalid_sizes(parameter):
    args = dict(horizon=1, windows=2, holdout=3, step=1)
    args[parameter] = False
    with pytest.raises(ValueError, match=parameter):
        forecast.tune(_data(), **args)


def test_no_released_trials():
    data = _data()
    data["available_at"] = pd.date_range("2024-02-05", periods=50)
    with pytest.raises(ValueError, match="No validation labels"):
        forecast.tune(
            data, {"fixed": _constant(10, [])}, horizon=1, windows=4, holdout=1
        )


def test_grid_records_parameters_for_unchanged_candidates():
    grid = forecast.grid(forecast.seasonal, period=[1, 2, 3])
    args = dict(horizon=1, windows=3, holdout=1)
    result = forecast.tune(_data(), grid, **args)
    assert result.parameters == {
        "trial-1": {"period": 1},
        "trial-2": {"period": 2},
        "trial-3": {"period": 3},
    }
    assert result.best_params == {"period": 1}
    grid["trial-1"] = forecast.seasonal(period=5)
    del grid["trial-2"]
    grid["extra"] = forecast.seasonal(period=1)
    changed = forecast.tune(_data(), grid, **args)
    assert changed.parameters == {"trial-3": {"period": 3}}
    assert not changed.best_params


def test_grid_and_explicit_models_work_without_optuna(monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)
    args = dict(horizon=1, windows=1, holdout=1)
    grid = forecast.grid(forecast.seasonal, period=[2])
    assert forecast.tune(_data(), grid, **args).best_params == {"period": 2}
    named = {"day": forecast.seasonal(period=1)}
    result = forecast.tune(_data(), named, **args)
    assert not result.parameters
    assert not result.best_params
    with pytest.raises(ImportError, match="optuna"):
        forecast.tune(_data(), suggest=lambda trial: named["day"], **args)


@pytest.mark.parametrize(
    "search, match",
    [
        (dict(seed=-1), "seed"),
        (dict(seed=True), "seed"),
        (dict(seed=2**32), "seed"),
        (dict(seed=1.5), "seed"),
        (dict(trials=0), "trials"),
        (dict(trials=False), "trials"),
        (dict(trials=1.5), "trials"),
        (dict(seed=42), "require suggest"),
        (dict(trials=1), "require suggest"),
        (dict(suggest={}), "callable suggest"),
        (dict(suggest=lambda trial: None, models={}), "instead of models"),
    ],
)
def test_search_settings(search, match):
    with pytest.raises(ValueError, match=match):
        forecast.tune(_data(), horizon=1, windows=2, holdout=2, **search)


def test_excess_holdout_rejected_before_trial_construction():
    with pytest.raises(ValueError, match="Not enough history"):
        forecast.tune(
            _data(),
            suggest=lambda trial: pytest.fail("Unexpected trial"),
            horizon=1,
            windows=1,
            holdout=51,
        )
