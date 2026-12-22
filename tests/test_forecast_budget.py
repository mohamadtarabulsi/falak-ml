# SPDX-License-Identifier: SUL-1.0
"""Search budgets only interrupt at complete validation boundaries."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _budget


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2024-02-01", periods=50), "y": range(50)}
    )


def _constant(value):
    def predict(history, future, *, freq):
        assert freq == "D"
        assert not history.empty
        return future.assign(prediction=value)

    return predict


def _forbidden(*args, **kwargs):
    raise AssertionError("unused candidate was evaluated")


@pytest.mark.parametrize("search", [forecast.tune, forecast.auto_forecast])
@pytest.mark.parametrize(
    "limit", [True, -2, 0, np.nan, np.inf, "1", np.timedelta64(2, "s"), 10**400]
)
def test_bad_time_limit(search, limit):
    with pytest.raises(ValueError, match="time_limit"):
        search(_data(), horizon=1, windows=3, holdout=2, time_limit=limit)


@pytest.mark.parametrize("patience", [True, 0, -1, 1.5, "1"])
def test_bad_patience(patience):
    with pytest.raises(ValueError, match="patience"):
        forecast.tune(
            _data(), horizon=1, windows=3, holdout=2, patience=patience
        )


@pytest.mark.parametrize("search", [forecast.tune, forecast.auto_forecast])
def test_clock_stops_after_complete_candidates(search, monkeypatch):
    monkeypatch.setattr(_budget, "perf_counter", iter([9, 9.5, 10]).__next__)
    models = {"a": _constant(9), "b": _constant(45), "c": _forbidden}
    result = search(
        _data(), models, horizon=1, windows=4, holdout=2, time_limit=1
    )
    assert result.search == _budget.SearchReport(3, 2, 1, "time_limit")
    assert result.validation.n.eq(4).all()
    assert set(result.validation.model) - {"blend"} == {"a", "b"}
    assert result.holdout.n.item() == 2
    assert result.holdout.mae.item() == pytest.approx(3.5)


@pytest.mark.parametrize("search", [forecast.tune, forecast.auto_forecast])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"metric": "balanced"},
        {"direction": True},
        {"direction_penalty": 5.0},
    ],
)
def test_patience_uses_released_validation_scores(search, options):
    models = {
        "first": _constant(5),
        "tie": _constant(5),
        "better": _constant(42),
        "worse": _constant(8),
        "same": _constant(42),
        "unused": _forbidden,
    }
    settings = dict(horizon=1, windows=4, holdout=2, patience=2, **options)
    result = search(_data(), models, **settings)
    assert result.search.completed == 5
    assert result.search.stopped_by == "patience"
    data = _data()
    data.loc[data.ds >= result.cutoff, "y"] = -999
    changed = search(data, models, **settings)
    pd.testing.assert_frame_equal(result.validation, changed.validation)
    assert changed.search.completed == 5


def test_grid_tracks_only_completed_settings_after_replacement():
    models = forecast.grid(_constant, value=[1, 2, 2, 45])
    models["trial-1"] = _constant(0)
    models["trial-4"] = _forbidden
    result = forecast.tune(
        _data(), models, horizon=1, windows=4, holdout=2, patience=1
    )
    assert result.best_model == "trial-2"
    assert result.best_params == {"value": 2}
    assert list(result.parameters) == ["trial-2", "trial-3"]


@pytest.mark.parametrize("search", [forecast.tune, forecast.auto_forecast])
def test_unreached_budget_preserves_result(search):
    models = forecast.grid(_constant, value=[10, 46, 40])
    settings = dict(horizon=2, windows=3, holdout=2)
    reference = search(_data(), models, **settings)
    assert reference.search is None
    result = search(_data(), models, patience=9, **settings)
    assert result.search.completed == 3
    assert result.search.stopped_by is None
    pd.testing.assert_frame_equal(result.validation, reference.validation)
    pd.testing.assert_frame_equal(result.holdout, reference.holdout)


def test_optuna_stops_between_trials():
    pytest.importorskip("optuna")

    def suggest(trial):
        return _constant(trial.suggest_int("number", 42, 42))

    result = forecast.tune(
        _data(),
        suggest=suggest,
        trials=10,
        patience=1,
        horizon=1,
        windows=4,
        holdout=2,
    )
    assert result.search.stopped_by == "patience"
    assert result.search.completed == 2
    assert result.search.requested == 10
    assert list(result.parameters) == ["trial-1", "trial-2"]
    assert result.best_params == {"number": 42}
