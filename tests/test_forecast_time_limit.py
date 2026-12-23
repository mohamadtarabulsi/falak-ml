# SPDX-License-Identifier: SUL-1.0
"""A time limit covers the whole fit and never leaves work behind."""

import itertools
import multiprocessing
import time

import joblib
import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _budget
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _side_by_side

ensemble = pytest.importorskip("sklearn.ensemble")
linear_model = pytest.importorskip("sklearn.linear_model")


def _data(size=60):
    steps = np.arange(size)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], size),
            "ds": np.tile(pd.date_range("2025-01-01", periods=size), 2),
            "y": np.r_[20 + steps % 7, 40 - steps % 5].astype(float),
        }
    )


class _Clock:
    """A clock that only the models below move."""

    now = 0.0

    def __call__(self):
        return self.now

    def local(self, seconds, shift=0.0):
        """Repeats the last value, which takes some seconds per date."""

        def model(history, future, *, freq):
            assert freq == "D"
            self.now += seconds
            last = history.groupby("unique_id")["y"].last()
            grid = future[["unique_id", "ds"]]
            return grid.assign(prediction=grid.unique_id.map(last) + shift)

        return model

    def pooled(self, seconds, alpha=1.0):
        """Returns a ridge regression that takes some seconds per fit."""
        clock = self

        class Slow(linear_model.Ridge):
            """Counts time in place of using it."""

            def fit(self, features, targets, sample_weight=None):
                clock.now += seconds
                return super().fit(features, targets, sample_weight)

        return forecast.regression(Slow(alpha), lags=(1, 2))


@pytest.fixture(name="clock")
def fixture_clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(_budget, "perf_counter", clock)
    return clock


def _never(*_args, **_kwargs):
    raise AssertionError("this model should not have started")


def _same(limited, reference):
    """Compares everything a user sees with a fit of the finished models."""
    assert limited.weights == reference.weights
    for name in ("predict", "leaderboard", "validation_predictions"):
        pd.testing.assert_frame_equal(
            getattr(limited, name)(), getattr(reference, name)()
        )


def _predictor():
    return forecast.Predictor(3, metric="mae")


def _limited(words, models, **options):
    """Fits with a time limit and checks the warning about what is left out."""
    with pytest.warns(UserWarning, match=words) as caught:
        fitted = _predictor().fit(_data(), models, windows=3, **options)
    assert len(caught) == 1 and caught[0].filename == __file__
    return fitted


def test_a_model_that_runs_out_of_time_is_dropped(clock, tmp_path):
    finished = {"good": clock.local(1.0), "other": clock.local(2.0, 3.0)}
    models = {**finished, "slow": clock.local(10.0), "last": _never}
    # The first two take 9 s for 3 dates, and the third 10 s for one date.
    words = "19 seconds. Not finished: slow. Not tried: last. Raise"
    limited = _limited(words, models, time_limit=15)
    assert limited.search_report == _budget.SearchReport(
        4, 2, 19.0, "time_limit"
    )
    assert limited.model_names == ("good", "other", "ensemble")
    row = limited.failed_models().iloc[0]
    assert (row["model"], row["stage"]) == ("slow", "validation")
    assert row["error"] == "TimeoutError"
    assert "time_limit was over after 1 of 3 validation" in row["message"]
    reference = _predictor().fit(_data(), finished, windows=3)
    assert reference.failed_models().empty
    _same(limited, reference)
    # The reason survives saving, like the reason of an error.
    path = tmp_path / "limited.falak"
    models = {"naive": forecast.model("naive"), "slow": clock.local(20.0)}
    trained = _limited("Not finished: slow. Raise", models, time_limit=15)
    trained.save(path)
    pd.testing.assert_frame_equal(
        forecast.Predictor.load(path).failed_models(), trained.failed_models()
    )


def test_the_first_model_and_the_last_date_always_finish(clock):
    # The limit is over on the first date, and later on the last date.
    for limit, finished in ((0.5, ["first"]), (14.0, ["first", "second"])):
        clock.now = 0.0
        models = {"first": clock.local(3.0), "second": clock.local(2.0)}
        if len(finished) == 1:
            fitted = _limited("Not tried: second", models, time_limit=limit)
        else:
            fitted = _predictor().fit(
                _data(), models, windows=3, time_limit=limit
            )
        assert fitted.leaderboard()["model"].isin([*finished, "ensemble"]).all()
        assert fitted.search_report.completed == len(finished)
        assert fitted.failed_models().empty


def test_models_that_fail_and_run_out_are_both_listed(clock):
    def fail(*_args, **_kwargs):
        raise ValueError("too short")

    models = {"broken": fail, "good": clock.local(1.0)}
    models["slow"] = clock.local(9.0)
    fitted = _limited(
        "Not finished: slow. Raise", models, time_limit=5, on_error="skip"
    )
    rows = fitted.failed_models().set_index("model")["error"]
    assert rows.to_dict() == {"broken": "ValueError", "slow": "TimeoutError"}
    assert fitted.search_report.completed == 1


@pytest.fixture(name="processes")
def fixture_processes(monkeypatch):
    """Gives any amount of slow work to two other processes."""
    monkeypatch.setattr(_side_by_side, "_COLD", 0.0)
    monkeypatch.setattr(_side_by_side, "_WARM", 0.0)
    monkeypatch.setattr(joblib, "cpu_count", lambda *args, **kwargs: 2)


def _workers():
    return [
        child
        for child in multiprocessing.active_children()
        if child.name.startswith("LokyProcess")
    ]


def _trees(rounds):
    learner = ensemble.HistGradientBoostingRegressor(max_iter=rounds)
    return forecast.regression(learner, strategy="direct")


@pytest.mark.usefixtures("processes")
def test_work_in_other_processes_ends_with_the_limit(clock):
    quick = {"quick": clock.local(0.0)}
    # A hundred thousand rounds would take minutes. The clock stands still, so
    # only the wait for the other processes can end them.
    models = {**quick, "slow": _trees(100_000)}
    limited = _limited("Not finished: slow", models, time_limit=0.5)
    row = limited.failed_models().iloc[0]
    assert row["model"] == "slow" and row["error"] == "TimeoutError"
    assert "after 0 of 3 validation" in row["message"]
    assert not _workers()
    _same(limited, _predictor().fit(_data(), quick, windows=3))


@pytest.mark.usefixtures("processes")
def test_the_first_model_may_wait_for_other_processes():
    models = {"trees": _trees(2), "last": _never}
    first = _limited("Not tried: last", models, time_limit=1e-9)
    del models["last"]
    _same(first, _predictor().fit(_data(), models, windows=3))


def test_waiting_for_other_processes_has_an_end():
    waiting = _side_by_side.Ahead([lambda: time.sleep(60)] * 2, 2)
    waiting.wait(0.2)
    start = time.perf_counter()
    with pytest.raises(multiprocessing.TimeoutError):
        waiting.take(0)
    assert time.perf_counter() - start < 30
    assert not _workers()


def test_time_is_kept_for_calibration_and_the_final_fit(clock):
    # Four seconds per fit: 12 for validation and 12 for the three fits after.
    models = {"first": clock.pooled(4.0), "second": clock.pooled(4.0, 9.0)}
    options = {"calibration_windows": 2}
    words = "Not finished: second"
    limited = _limited(words, models, time_limit=40, **options)
    assert clock.now <= 40
    # Both would need 48 s, so the second stops halfway through.
    assert limited.failed_models()["model"].tolist() == ["second"]
    clock.now = 0.0
    both = _predictor().fit(
        _data(), models, windows=3, time_limit=49, **options
    )
    assert clock.now == 48 and both.failed_models().empty


def test_a_second_target_does_not_count_as_a_later_fit(clock, monkeypatch):
    """The default models try changes on the first date after all levels."""
    models = {"first": clock.pooled(1.0), "second": clock.pooled(1.0)}
    monkeypatch.setattr(
        fitting.Config, "defaults", lambda *_, **__: dict(models)
    )
    # Four validation fits and a final one for each, with nothing to spare.
    fitted = _predictor().fit(
        _data(), exclude=["naive", "seasonal"], windows=3, time_limit=10
    )
    assert clock.now == 10 and fitted.search_report.completed == 2
    assert fitted.model_names == ("first", "second", "ensemble")


def test_models_without_a_final_fit_keep_no_time(clock):
    models = {"first": clock.local(4.0), "second": clock.local(4.0, 1.0)}
    fitted = _predictor().fit(_data(), models, windows=3, time_limit=22)
    assert fitted.search_report.completed == 2 and clock.now == 24


def test_a_trial_that_runs_out_of_time_is_dropped(clock):
    pytest.importorskip("optuna")
    records = []
    result = forecast.tune_predictor(
        _data(),
        _predictor(),
        suggest=lambda trial: clock.pooled(1.0),
        windows=3,
        trials=4,
        time_limit=12,
        on_trial=lambda name, _, record: records.append((name, record.state)),
    )
    # Each trial takes 3 s, and only the winner has a final fit of 1 s.
    assert clock.now == 12
    assert result.search == _budget.SearchReport(4, 3, 11.0, "time_limit")
    assert result.validation["model"].nunique() == 3
    assert result.failures["model"].tolist() == ["trial-4"]
    assert "2 of 3" in result.failures["message"].item()
    assert [name for name, _ in records] == [f"trial-{i}" for i in range(1, 5)]
    assert [state.name for _, state in records] == [*["COMPLETE"] * 3, "FAIL"]


def test_a_search_whose_last_trial_ran_out_of_time_can_be_saved(
    monkeypatch, tmp_path
):
    pytest.importorskip("optuna")
    # Every look at the clock takes a second.
    monkeypatch.setattr(_budget, "perf_counter", itertools.count().__next__)
    result = forecast.tune_predictor(
        _data(),
        _predictor(),
        suggest=lambda trial: forecast.regression(lags=(1, 2)),
        windows=3,
        trials=2,
        time_limit=3,
        storage=f"sqlite:///{tmp_path}/study.db",
        study_name="limited",
    )
    assert result.search.stopped_by == "time_limit"
    assert result.failures["model"].tolist() == ["trial-2"]
    path = tmp_path / "search.falak"
    result.save(path, data_only=True)
    restored = forecast.PredictorTuningResult.load(path)
    assert restored.search == result.search
    pd.testing.assert_frame_equal(restored.failures, result.failures)
