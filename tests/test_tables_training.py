# SPDX-License-Identifier: SUL-1.0
"""Checks how trees and other models are trained in time."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml import _native
from falak_ml.tables import _answers
from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _training
from tests import training_data

_LIBRARIES = _boosters.installed()


@pytest.fixture(name="clock")
def _clock(monkeypatch):
    """Gives the budget and the models a clock to wind."""
    clock = training_data.Clock()
    for module in (_budget, _training):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(clock, "perf_counter", clock.monotonic, raising=False)
    return clock


@pytest.mark.parametrize("library", _LIBRARIES)
@pytest.mark.parametrize("classes", [False, True])
def test_boosters_stop_when_held_out_rows_say_so(library, classes):
    inputs, answers = training_data.waves()
    if classes:
        answers = (answers > 0.5).astype(int)
    new, truth = training_data.waves(seed=1, noise=0.0)
    model = _boosters.Booster(library, classes)
    model.watch(inputs[:300], answers[:300], inputs[300:], answers[300:], 60)
    assert 10 < model.trees_ < 1500
    # Training went on for 80 trees to be sure, but they aren't used.
    assert model.trained_ - model.trees_ == pytest.approx(80, abs=1)
    if classes:
        named = model.predict(new) == (truth > 0.5)
        assert named.mean() > 0.85
        assert model.predict_proba(new).shape == (400, 2)
    else:
        assert np.abs(model.predict(new) - truth).mean() < 0.2


@pytest.mark.parametrize("library", _LIBRARIES)
def test_boosters_use_the_chosen_number_of_trees(library):
    inputs, answers = training_data.waves()
    model = _boosters.Booster(library, False)
    model.watch(inputs[:300], answers[:300], inputs[300:], answers[300:], 60)
    usual = np.ptp(model.predict(inputs))
    model.trees_ = 3
    again = _boosters.Booster(library, False, trees=3)
    again.fit(inputs[:300], answers[:300])
    for few in (model, again):
        assert 0.02 < np.ptp(few.predict(inputs)) / usual < 0.2


@pytest.mark.parametrize("library", _LIBRARIES)
def test_boosters_stop_when_time_is_up(library):
    inputs, answers = training_data.waves()
    model = _boosters.Booster(library, False)
    model.watch(inputs[:300], answers[:300], inputs[300:], answers[300:], 0)
    assert 1 <= model.trees_ <= 2
    # The other folds can have had time for more trees.
    few = model.predict(inputs)
    model.trees_ = 50
    np.testing.assert_allclose(model.predict(inputs), few, atol=0.1)


@pytest.mark.parametrize("library", _LIBRARIES)
def test_boosters_skip_held_out_classes_that_training_lacks(library):
    inputs, _ = training_data.waves()
    answers = np.arange(400) % 2
    answers[399] = 2
    model = _boosters.Booster(library, True)
    model.watch(inputs[:300], answers[:300], inputs[300:], answers[300:], 5)
    assert model.classes_.tolist() == [0, 1]


def test_each_fold_is_scored_with_the_trees_of_the_others():
    found = []

    class Counted:
        """Records the number of trees at each prediction."""

        def __init__(self, trees):
            self.trees_ = trees

        def predict(self, inputs):
            """Returns the number of trees for each row."""
            found.append(self.trees_)
            return np.full(len(inputs), self.trees_)

    models = [Counted(count) for count in (10, 20, 60)]
    held = [training_data.held(1, pd.DataFrame({"x": [1, 1]}))] * 3
    kinds = _answers.Answers("regression", "rmse")
    values = _training.agree_on_trees(kinds, models, held)
    assert found == [40, 35, 15]
    assert [value.item() for value in values] == found
    assert [model.trees_ for model in models] == [30] * 3


def test_budget_shares_half_until_the_last_model(clock):
    budget = _budget.Budget(80)
    clock.now += 20
    assert budget.left() == 60
    assert budget.share(waiting=3) == 30
    assert budget.share(waiting=0) == 60
    budget.hold(10)
    assert budget.left() == 50
    endless = _budget.Budget(None)
    endless.hold(10)
    assert endless.share(waiting=2) == math.inf


def test_models_that_leave_gaps_are_left_out():
    class Gaps(dummy.DummyRegressor):
        """Has no prediction for the first row."""

        def predict(self, X, return_std=False):
            """Returns a gap and then the mean."""
            found = super().predict(X, return_std)
            found[0] = np.nan
            return found

    table, folds = training_data.table(100)
    lineup = {"guess": dummy.DummyRegressor(), "gaps": Gaps()}
    results = table.compare(lineup, folds, 1, _budget.Budget(None))
    assert list(results.predictions) == ["guess"]
    assert "missing or infinite" in results.failures["gaps"]


class _Grower(_boosters.Booster):
    """Prepares for two seconds and then adds ten trees a second."""

    clock: training_data.Clock
    given: list[float] = []

    def fit(self, inputs, answers):
        """Winds the clock."""
        del inputs, answers
        self.clock.now += 2 + self.trees / 10
        return self

    def watch(self, inputs, answers, held, checks, seconds, weights=None):
        """Takes a second more than allowed."""
        del inputs, answers, held, checks, weights
        self.given.append(round(seconds, 6))
        self.clock.now += seconds + 1
        self.trees_ = 7
        return self

    def predict(self, inputs):
        """Returns zeros."""
        return np.zeros(len(inputs))


@pytest.mark.parametrize(
    "seconds, step", [(math.inf, 0.03), (60, 0.03), (20, 0.06), (1, 0.3)]
)
def test_trees_take_larger_steps_when_there_is_time_for_few(
    clock, monkeypatch, seconds, step
):
    monkeypatch.setattr(_boosters, "time", clock)
    _Grower.clock = clock
    model = _Grower("lightgbm", False, {"num_leaves": 8})
    found = model.hurry(None, None, seconds)
    # Without a change the library keeps its usual step of 0.03.
    assert found.options.get("learning_rate", 0.03) == pytest.approx(step)
    assert found.options["num_leaves"] == 8


def test_boosters_share_the_time_that_is_left_and_are_never_given_up(
    clock, monkeypatch
):
    monkeypatch.setattr(_boosters, "time", clock)
    training_data.Slow.clock = _Grower.clock = clock
    _Grower.given = []
    table, folds = training_data.table(100)
    lineup = {
        "quick": training_data.Slow(0),
        "trees": _Grower("lightgbm", False),
    }
    # A quarter more than 54.7 seconds leaves time for a last fit.
    results = table.compare(lineup, folds, 1, _budget.Budget(1.25 * 54.7))
    # Two trials take 4.7 seconds. Every fold then runs a second late.
    assert _Grower.given == [10, 9.75, 9.416667, 8.916667, 7.916667]
    assert list(results.predictions) == ["quick", "trees"]


def test_models_that_cannot_hurry_keep_their_whole_share(clock):
    training_data.Slow.clock = clock
    table, folds = training_data.table(100)
    lineup = {
        "quick": training_data.Slow(0),
        "slow": training_data.Slow(5.9),
        "last": training_data.Slow(1),
    }
    # It may use 30 of the 60 seconds and needs 29.5. A model that saves time
    # for a last fit would have only 24.
    results = table.compare(lineup, folds, 1, _budget.Budget(60))
    assert not results.failures


def test_slow_models_are_given_up_after_one_fold(clock):
    training_data.Slow.clock, training_data.Slow.fits = clock, 0
    table, folds = training_data.table(100)
    lineup = {
        "quick": training_data.Slow(1),
        "slow": training_data.Slow(20),
        "last": training_data.Slow(2),
    }
    results = table.compare(lineup, folds, 1, _budget.Budget(60))
    assert list(results.predictions) == ["quick", "last"]
    assert "needs about 100 seconds" in results.failures["slow"]
    assert training_data.Slow.fits == 5 + 1 + 5


def test_a_few_rows_show_that_a_model_is_too_slow(clock):
    training_data.Slow.clock, training_data.Slow.fits = clock, 0
    table, folds = training_data.table(5000)
    # A fold has 4,000 rows. The trial of 2,000 takes 10 of the 60 seconds.
    lineup = {
        "quick": training_data.Slow(0),
        "slow": training_data.Slow(0, 5e-3),
    }
    results = table.compare(lineup, folds, 1, _budget.Budget(60))
    assert "needs about 20 seconds per fold" in results.failures["slow"]
    assert (training_data.Slow.fits, clock.now) == (5 + 1, 110)
    lineup["slow"] = training_data.Slow(0, 1e-3)
    results = table.compare(lineup, folds, 1, _budget.Budget(60))
    assert not results.failures


@pytest.mark.parametrize(
    "classes, names, random",
    [
        (0, ["lightgbm", "catboost", "xgboost"], False),
        (10, ["lightgbm", "catboost", "xgboost"], False),
        (11, ["lightgbm", "xgboost", "catboost"], True),
    ],
)
def test_many_classes_change_the_order_of_the_libraries(
    monkeypatch, classes, names, random
):
    monkeypatch.setattr(_native, "usable", lambda name: True)
    models = _boosters.suited(classes)
    assert list(models) == names
    assert models["lightgbm"].options == (
        {"extra_trees": True} if random else None
    )
    assert all(model.classes == bool(classes) for model in models.values())
    monkeypatch.setattr(_native, "usable", lambda name: False)
    assert not _boosters.suited(classes)
