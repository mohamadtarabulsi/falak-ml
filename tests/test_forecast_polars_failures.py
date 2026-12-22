# SPDX-License-Identifier: SUL-1.0
"""Checks that a failed candidate leaves the rest of a Polars search alone."""

import datetime

import pytest
from sklearn import dummy, linear_model

from falak_ml import forecast

pl = pytest.importorskip("polars")

_COLUMNS = ["model", "stage", "error", "message"]


class _LateFailure(dummy.DummyRegressor):
    """Fails after the first window has already supplied forecasts."""

    def __init__(self, limit=68):
        super().__init__()
        self.limit = limit

    def fit(self, X, y, sample_weight=None):
        if len(y) >= self.limit:
            raise RuntimeError("estimator\nran out of iterations")
        return super().fit(X, y, sample_weight=sample_weight)


def _panel():
    """One series of 80 rows and one of 20 rows, both ending together."""
    start = datetime.datetime(2025, 1, 1)
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": start + datetime.timedelta(days=day),
                "y": float(day * day % 31),
            }
            for name, first in (("long", 0), ("short", 60))
            for day in range(first, 80)
        ]
    )


def _tune(models=None, **options):
    options = {"lags": (1,), **options}
    return forecast.tune_polars(
        _panel(), models, horizon=2, windows=3, **options
    )


def test_skips_a_model_and_lags_that_do_not_fit() -> None:
    """The others keep the scores and forecasts that they have alone."""
    good = {"ridge": linear_model.Ridge(), "mean": dummy.DummyRegressor()}
    models = {
        "broken": _LateFailure(),
        "ridge": good["ridge"],
        "deep": linear_model.Ridge(),
        "mean": good["mean"],
    }
    options = {"configurations": {"deep": {"lags": (1, 15)}}}
    with pytest.raises(RuntimeError, match="estimator"):
        _tune(models, **options)
    expected = _tune(good, holdout=1)
    actual = _tune(models, **options, holdout=1, on_error="skip")
    assert expected.failures.columns == _COLUMNS
    assert expected.failures.is_empty()
    assert actual.failures.rows()[0] == (
        "broken",
        "fit",
        "RuntimeError",
        "estimator ran out of iterations",
    )
    model, stage, error, message = actual.failures.rows()[1]
    assert (model, stage, error) == ("deep", "forecast", "ValueError")
    # Two of the 20 rows are reserved and three windows take six more.
    assert "short has no lag15 for the forecast from 2025-03-14" in message
    assert actual.leaderboard.equals(expected.leaderboard)
    assert actual.backtest.equals(expected.backtest)
    assert actual.holdout.equals(expected.holdout)
    assert actual.fitted.predict().equals(expected.fitted.predict())


def test_auto_polars_drops_one_configuration() -> None:
    """The option reaches the search through every wrapper."""
    result = forecast.auto_polars(
        _panel(),
        horizon=1,
        windows=2,
        families=("ridge", "linear"),
        lags=(1,),
        configurations={"ridge_direct": {"lags": (1, 40)}},
        on_error="skip",
    )
    assert result.best_model == "linear_direct"
    assert result.failures["model"].to_list() == ["ridge_direct"]


def test_adaptive_search_goes_on() -> None:
    """A failed trial uses a slot, but neither patience nor a rank."""
    pytest.importorskip("optuna")
    states = []

    def suggest(trial):
        alpha = trial.suggest_float("alpha", 1, 2)
        broken = trial.number == 1
        return _LateFailure() if broken else linear_model.Ridge(alpha=alpha)

    def record(name, _, trial):
        states.append((name, trial.state.name))

    result = _tune(
        suggest=suggest,
        trials=4,
        patience=2,
        on_trial=record,
        on_error="skip",
    )
    names = [f"trial-{index}" for index in (1, 2, 3, 4)]
    good = [name for name in names if name != "trial-2"]
    assert states == [
        (name, "COMPLETE" if name in good else "FAIL") for name in names
    ]
    assert result.failures["model"].to_list() == ["trial-2"]
    assert list(result.parameters) == good
    assert sorted(result.leaderboard["model"]) == good
    assert (result.search.requested, result.search.completed) == (4, 3)


def test_errors_that_still_stop() -> None:
    """Nothing is hidden when no candidate is left or the winner fails."""
    broken = {"broken": _LateFailure()}
    with pytest.raises(ValueError, match="No model completed.*iterations"):
        _tune(broken, on_error="skip")
    with pytest.raises(ValueError, match="on_error"):
        _tune(on_error="ignore")
    # 94 rows train the last window and 98 the final fit.
    with pytest.raises(RuntimeError, match="estimator"):
        _tune({"late": _LateFailure(95)}, on_error="skip")
    with pytest.raises(ValueError, match="fit options"):
        _tune(unknown=1, on_error="skip")


def test_earlier_winner_must_finish_again(tmp_path) -> None:
    """A resumed search does not go on from a winner that now fails."""
    pytest.importorskip("optuna")
    file = tmp_path / "trials.db"
    options = {
        "trials": 1,
        "storage": f"sqlite:///{file}",
        "study_name": "polars",
        "on_error": "skip",
    }
    healthy = [True]

    def suggest(trial):
        trial.suggest_float("alpha", 1, 2)
        return linear_model.Ridge() if healthy[0] else _LateFailure()

    _tune(suggest=suggest, **options)
    healthy[0] = False
    with pytest.raises(RuntimeError, match="estimator"):
        _tune(suggest=suggest, resume=True, **options)
