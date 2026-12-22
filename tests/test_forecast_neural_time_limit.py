# SPDX-License-Identifier: SUL-1.0
"""Ends neural training on time, with a clock that the tests control."""

import dataclasses
import itertools
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from falak_ml.forecast import _neural_resume

_UPDATES = 4


def _panel(series=2):
    index = np.arange(24)
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"s{number}",
                "ds": pd.date_range("2025", periods=len(index)),
                "y": np.sin(index / 4 + number) + index / 5,
            }
        )
        for number in range(series)
    ]
    return pd.concat(frames, ignore_index=True)


def _recipe(kind="shared", **options):
    build = forecast.joint_neural if kind == "joint" else forecast.neural
    settings = {
        "context": 6,
        "block_size": 2,
        "epochs": 5,
        "batch_size": 4 if kind == "joint" else 8,
        "dropout": 0.0 if kind == "joint" else 0.2,
        "seed": 3,
        "max_batches_per_epoch": _UPDATES,
    }
    return build("mlp", **(settings | options))


@pytest.fixture(name="clock")
def _clock(monkeypatch):
    """Lets every optimizer update take one second and the rest no time."""
    clock = types.SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    update = torch.optim.Adam.step

    def step(self, closure=None):
        clock.now += 1
        return update(self, closure)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    monkeypatch.setattr(_neural_resume, "time", clock)
    return clock


def _same(first, second, panel):
    assert first.training.validation_mae == second.training.validation_mae
    assert first.training.train_loss == second.training.train_loss
    assert first.training.learning_rates == second.training.learning_rates
    pd.testing.assert_frame_equal(
        first.predict(panel, horizon=3),
        second.predict(panel, horizon=3),
        check_exact=True,
    )


@pytest.mark.parametrize("kind", ["shared", "joint"])
@pytest.mark.parametrize("windows", [0, 2])
def test_unfinished_epoch_is_dropped(kind, windows, clock):
    """The third epoch loses three updates when the time is up."""
    panel = _panel()
    recipe = _recipe(kind, validation_windows=windows)
    start = clock.now
    model = recipe.fit(panel, time_limit=2 * _UPDATES + 3)
    assert clock.now == start + 2 * _UPDATES + 3
    assert model.training.epochs_run == 2
    assert model.training.stopped_by == "time_limit"
    shorter = _recipe(kind, validation_windows=windows, epochs=2).fit(panel)
    assert shorter.training.stopped_by is None
    _same(model, shorter, panel)


def test_first_epoch_always_finishes(clock):
    start = clock.now
    model = _recipe().fit(_panel(), time_limit=0.5)
    assert clock.now == start + _UPDATES
    assert model.training.epochs_run == 1
    assert model.training.stopped_by == "time_limit"


@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize("windows", [0, 2])
def test_limited_runs_continue_exactly(windows, tmp_path):
    """Each call has its own limit and together they equal one long fit."""
    panel = _panel()
    recipe = _recipe(validation_windows=windows)
    options = {
        "checkpoint": tmp_path / "last.npz",
        "resume": "auto",
        "time_limit": 2 * _UPDATES + 1,
    }
    epochs = []
    for _ in range(3):
        model = recipe.fit(panel, **options)
        epochs.append((model.training.epochs_run, model.training.stopped_by))
    assert epochs == [(2, "time_limit"), (4, "time_limit"), (5, None)]
    expected = recipe.fit(panel)
    assert model.training == expected.training
    _same(model, expected, panel)


@pytest.mark.usefixtures("clock")
def test_other_ways_to_train(tmp_path):
    """Updates and stores accept the same limit."""
    panel = _panel()
    limit = 2 * _UPDATES + 1
    recipe = _recipe()
    parent = recipe.fit(panel, time_limit=limit)
    dataset = recipe.training_dataset(panel)
    _same(recipe.fit_from_dataset(dataset, time_limit=limit), parent, panel)
    tuned = parent.fine_tune(panel, epochs=5, time_limit=limit)
    assert tuned.training.epochs_run == 2
    _same(tuned, parent.fine_tune(panel, epochs=2), panel)
    joint = _recipe("joint").fit(panel, time_limit=limit)
    tuned = joint.fine_tune(panel, epochs=5, time_limit=limit)
    assert tuned.training.stopped_by == "time_limit"
    tuned.save(tmp_path / "joint.npz")
    loaded = forecast.load_joint_neural(tmp_path / "joint.npz")
    assert loaded.training == tuned.training
    series = {name: rows for name, rows in panel.groupby("unique_id")}
    store = forecast.series_windows(
        recipe,
        {name: len(rows) for name, rows in series.items()},
        lambda name, start, end: series[name].iloc[start:end],
    )
    model = forecast.fit_from_store(recipe, store, time_limit=limit)
    assert model.training.epochs_run == 2


@pytest.mark.parametrize("value", [0, -1, True, "60", np.inf, np.nan])
def test_invalid_time_limit(value):
    message = "time_limit must be a finite positive number of seconds"
    for kind in ("shared", "joint"):
        with pytest.raises(ValueError, match=message):
            _recipe(kind).fit(_panel(), time_limit=value)


def test_report_names_the_rule_that_ended_training():
    panel = _panel()
    recipe = _recipe(validation_windows=2, patience=1, min_delta=1e6)
    assert recipe.fit(panel).training.stopped_by == "patience"
    model = _recipe().fit(panel, callbacks=[lambda event: event.epoch < 2])
    assert model.training.stopped_by == "callback"


def _uneven_clocks(parameters, **settings):
    """Builds Adam in a process whose clock runs faster than the first one."""
    step = 1 + 9 * torch.distributed.get_rank()
    ticks = itertools.count(step=step)
    _neural_resume.time = types.SimpleNamespace(monotonic=lambda: next(ticks))
    return torch.optim.Adam(parameters, **settings)


def test_first_process_reads_the_clock_for_all():
    """The clock ticks at the start and before each update after epoch one."""
    panel = _panel()
    options = forecast.TrainingOptions(optimizer=_uneven_clocks)
    recipe = _recipe(devices=2, device="cpu", dropout=0.0)
    model = recipe.fit(panel, training_options=options, time_limit=_UPDATES + 1)
    assert model.training.epochs_run == 2
    assert model.training.stopped_by == "time_limit"
    one = dataclasses.replace(recipe, epochs=2, devices=1).fit(panel)
    pd.testing.assert_frame_equal(
        model.predict(panel, horizon=3),
        one.predict(panel, horizon=3),
        rtol=1e-4,
    )
