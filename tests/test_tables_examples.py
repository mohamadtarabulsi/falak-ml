# SPDX-License-Identifier: SUL-1.0
"""Checks how many examples pretrained models read and what they predict."""

import dataclasses
import math
import types

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml import tables
from falak_ml.tables import _answers
from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _examples
from falak_ml.tables import _folds
from falak_ml.tables import _serving
from falak_ml.tables import _training
from falak_ml.tables import table_models
from tests import training_data


@pytest.fixture(name="clock")
def _clock(monkeypatch):
    """Gives the budget and the examples a clock to wind."""
    clock = training_data.Clock()
    for module in (_budget, _examples, _training):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(clock, "perf_counter", clock.monotonic, raising=False)
    return clock


class _Reader(table_models.InContext):
    """Takes a millisecond per example and answers with their mean."""

    clock: training_data.Clock

    def __init__(self, rows=None, cost=1e-3, wait=0.0, once=True, skip=()):
        self.rows = rows
        self.cost = cost
        self.wait = wait
        self.once = once
        self.skip = skip
        self.classes = False

    def _remembers(self):
        return self.once

    def _read(self):
        if self.once:
            self.clock.now += self.cost * len(self.inputs_)
        return types.SimpleNamespace(predict=self._mean)

    def _mean(self, inputs):
        self.clock.now += self.wait * len(inputs)
        if not self.once:
            both = len(self.inputs_) + len(inputs)
            self.clock.now += self.cost * both
        return np.full(len(inputs), self.answers_.mean())


@pytest.fixture(name="reader")
def _reader(clock):
    """Lets the stand-in model wind the shared clock."""
    _Reader.clock = clock
    return clock


def _empty_folds(train: int, held: int) -> list[_folds.Fold]:
    """Provides five folds of a given size."""
    inputs = pd.DataFrame({"x": np.arange(train + held, dtype=float)})
    return [training_data.held(train, inputs)] * 5


# Trials with 20, 100, 300 and 1,000 examples take 1.42 seconds. The plan
# expects a multiple of 1,000 examples to take that multiple ** 1.35 seconds.
_TRIED = 1.42
_FOUR, _FIVE, _EIGHT = 4**1.35, 5**1.35, 8**1.35


@pytest.mark.usefixtures("reader")
def test_large_tables_are_scored_on_a_sample_of_few_folds():
    folds = _empty_folds(8000, 2000)
    # Reads 8,000 rows for each of two folds and then the whole table.
    chosen, rows = _examples.plan(_Reader(), folds, _TRIED + 3.01 * _EIGHT)
    assert chosen.rows is None
    assert [len(places) for places in rows] == [1000, 2000]
    assert (rows[0][0], rows[0][-1]) == (0, 1999)
    assert len(set(rows[0])) == 1000


@pytest.mark.usefixtures("reader")
def test_reading_more_rows_matters_more_than_a_second_fold():
    folds = _empty_folds(8000, 2000)
    chosen, rows = _examples.plan(_Reader(), folds, _TRIED + 2.01 * _EIGHT)
    assert chosen.rows is None
    assert [len(places) for places in rows] == [2000]
    chosen, rows = _examples.plan(_Reader(), folds, _TRIED + _FIVE)
    assert chosen.rows == pytest.approx(5000, abs=1)
    assert [len(places) for places in rows] == [2000]
    # Folds of 400 rows are kept, as fewer than three say too little.
    folds = _empty_folds(8000, 400)
    _, rows = _examples.plan(_Reader(), folds, _TRIED + _FIVE)
    assert [len(places) for places in rows] == [400] * 3


@pytest.mark.usefixtures("reader")
def test_the_whole_table_is_not_read_again_by_models_with_fewer_rows():
    folds = _empty_folds(8000, 2000)
    seconds = _TRIED + 2.01 * _FOUR
    chosen, rows = _examples.plan(_Reader(rows=4000), folds, seconds)
    assert chosen.rows == 4000
    assert [len(places) for places in rows] == [1000, 2000]


@pytest.mark.usefixtures("reader")
def test_slow_predictions_leave_time_for_fewer_examples():
    folds = _empty_folds(8000, 2000)
    # Predicting 100 rows in each trial and 2,000 later takes 0.4 and 2.6 s.
    seconds = _TRIED + 0.4 + 2.6 + _FIVE
    chosen, _ = _examples.plan(_Reader(wait=1e-3), folds, seconds)
    assert chosen.rows == pytest.approx(5000, abs=1)


@pytest.mark.usefixtures("reader")
def test_models_that_forget_read_the_examples_for_each_prediction():
    folds = _empty_folds(8000, 2000)
    # It takes 1.3 ms per example and per row to predict.
    seconds = _TRIED + 0.4 + 1.3 * (5 + 2)
    chosen, rows = _examples.plan(_Reader(once=False), folds, seconds)
    assert chosen.rows == pytest.approx(5000, abs=1)
    assert [len(places) for places in rows] == [2000]


@pytest.mark.usefixtures("reader")
def test_small_tables_are_read_whole():
    folds = _empty_folds(800, 200)
    chosen, rows = _examples.plan(_Reader(), folds, 60)
    assert chosen.rows is None
    assert [len(places) for places in rows] == [200] * 5


@pytest.mark.usefixtures("reader")
def test_without_a_limit_every_row_is_scored():
    folds = _empty_folds(8000, 2000)
    chosen, rows = _examples.plan(_Reader(rows=4000), folds, math.inf)
    assert chosen.rows == 4000
    assert [len(places) for places in rows] == [2000] * 5


@pytest.mark.usefixtures("reader")
def test_too_slow_pretrained_models_are_given_up():
    folds = _empty_folds(8000, 2000)
    # The trial with 1,000 examples would take most of the time.
    with pytest.raises(_budget.OutOfTime, match="to read only 413 rows"):
        _examples.plan(_Reader(cost=1e-2), folds, 8)


@pytest.mark.usefixtures("reader")
def test_a_slow_start_does_not_hide_that_there_is_time():
    class Starter(_Reader):
        """Needs a second before it reads anything."""

        def _read(self):
            self.clock.now += 1
            return super()._read()

    folds = _empty_folds(1000, 250)
    # From 100 examples, 1,000 seem to take 25 seconds, but it is 2.
    chosen, rows = _examples.plan(Starter(), folds, 28)
    assert (chosen.rows, len(rows)) == (None, 5)


def test_samples_keep_class_shares_and_the_order_of_rows():
    answers = np.repeat([0, 1, 2, 3], [700, 250, 49, 1])
    chosen = table_models.sample(answers, True, 100)
    assert np.bincount(answers[chosen]).tolist() == [70, 25, 5]
    assert np.all(np.diff(chosen) > 0)
    np.testing.assert_array_equal(
        table_models.sample(answers, True, 5000), np.arange(1000)
    )
    numbers = table_models.sample(np.arange(1000.0), False, 100)
    assert len(numbers) == 100
    assert np.all(np.diff(numbers) > 0)
    assert numbers.mean() == pytest.approx(500, abs=100)


@pytest.mark.usefixtures("reader")
def test_whole_tables_are_read_again_for_new_rows():
    table, folds = training_data.table(300)
    lineup = {"all": _Reader(), "some": _Reader(rows=30)}
    results = table.compare(lineup, folds, 1, _budget.Budget(None))
    held = [
        ["model_" in vars(m) for m in p.models.values()] for p in results.parts
    ]
    assert held == [[False] * 2] * 4 + [[True] * 2]
    some, every = list(table.serve(results.parts))
    assert {name: len(m.answers_) for name, m in some.models.items()} == {
        "some": 30
    }
    assert {name: len(m.answers_) for name, m in every.models.items()} == {
        "all": 300
    }


@pytest.mark.usefixtures("reader")
def test_scores_use_only_rows_that_every_model_predicted(monkeypatch):
    monkeypatch.setattr(_examples, "_CHECKS", 90)
    table, folds = training_data.table(300)
    lineup = {"guess": dummy.DummyRegressor(), "reader": _Reader()}
    results = table.compare(lineup, folds, 1, _budget.Budget(1000))
    assert np.bincount(results.folds).tolist() == [0, 0, 0, 30, 60]
    assert set(results.rows[-60:]) == set(folds[-1].test)
    assert [len(part.models) for part in results.parts] == [1, 1, 1, 2, 2]
    for found in results.predictions.values():
        assert found.shape == (90, 1)
        assert np.isfinite(found).all()


@pytest.mark.parametrize("ordered, held", [(False, 0.312), (True, 4.312)])
def test_time_is_set_aside_to_train_on_every_row(reader, ordered, held):
    training_data.Slow.clock = reader
    table, folds = training_data.table(300)
    table = dataclasses.replace(table, ordered=ordered)
    budget = _budget.Budget(1000)
    began = reader.now
    # The reader takes 0.24 s per fold after trials of 0.36 s.
    lineup = {
        "mean": training_data.Slow(2),
        "again": training_data.Slow(2),
        "reader": _Reader(),
    }
    table.compare(lineup, folds, 1, budget)
    used = 1000 - (reader.now - began) - budget.left()
    assert used == pytest.approx(held, abs=0.01)


def test_encoding_the_table_a_last_time_fits_the_limit(reader, monkeypatch):
    """Five folds and the whole table take 10 seconds each to encode."""
    training_data.Slow.clock = reader
    learn = _encoding.Encoder.learn

    def slowly(*options):
        reader.now += 10
        return learn(*options)

    monkeypatch.setattr(_encoding.Encoder, "learn", slowly)
    inputs, answers = training_data.waves(300)
    model = tables.TablePredictor("y")
    began = reader.now
    # About 38 seconds are left for the second model, which needs 48.
    lineup = {"reader": _Reader(), "slow": training_data.Slow(9.5)}
    model.fit(inputs.assign(y=answers), lineup, time_limit=100, n_jobs=1)
    assert 60 < reader.now - began < 100
    assert "slow: OutOfTime" in model.report()


def test_mixes_average_each_model_over_the_parts_that_hold_it():
    kinds = _answers.Answers("regression", "rmse")
    frame = pd.DataFrame({"x": [0.0, 1.0]})
    encoder = _encoding.Encoder((_columns.Column("x", "number"),))
    encoder.fit(frame)

    def constant(value):
        return types.SimpleNamespace(
            predict=lambda inputs: np.full(len(inputs), value)
        )

    parts = [
        _serving.Part(encoder, {"a": constant(1.0)}),
        _serving.Part(encoder, {"a": constant(3.0)}),
        _serving.Part(encoder, {"b": constant(10.0)}),
    ]
    found = _serving.average(parts, frame, kinds, {"a": 0.75, "b": 0.25})
    np.testing.assert_allclose(found, [[4.0], [4.0]])
