# SPDX-License-Identifier: SUL-1.0
"""Exercises validation callbacks and live publication of trained weights."""

import copy
import dataclasses
import errno
import os

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _neural_best
from falak_ml.forecast.neural_training import StopAtMAE


@pytest.fixture(name="panel")
def _panel():
    pytest.importorskip("torch")
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 20),
            "ds": np.tile(pd.date_range("2024", periods=20), 2),
            "y": np.sin(np.arange(40)),
        }
    )


def _recipe(windows=2):
    return forecast.neural(
        "gru",
        context=4,
        hidden_size=4,
        batch_size=8,
        epochs=6,
        learning_rate=0.01,
        validation_windows=windows,
        min_delta=1e6 if windows else 0.0,
        patience=7 if windows else None,
    )


def _check_archive(path, fitted, panel):
    loaded = forecast.load_neural(path)
    assert loaded.recipe == fitted.recipe
    assert loaded.fields == fitted.fields
    assert loaded.cutoff == fitted.cutoff
    assert loaded.training is None
    pd.testing.assert_frame_equal(
        loaded.predict(panel, horizon=2), fitted.predict(panel, horizon=2)
    )


def test_stop_at_target(panel, tmp_path):
    """Reaching a target includes equality and runs all remaining observers."""
    before = panel.ds.dt.day <= 18
    recipe = _recipe()
    events = []
    path = tmp_path / "best.npz"
    fitted = recipe.fit(
        panel[before],
        validation_data=panel[~before],
        best_checkpoint=path,
        callbacks=[StopAtMAE(100), events.append],
    )
    assert fitted.training.epochs_run == len(events) == 1
    event = events[0]
    assert event.epochs_planned == 6
    assert event.train_windows == 28
    assert event.minibatches == 4
    assert event.best_validation_mae == event.validation_mae
    assert event.stale_epochs == 0
    assert StopAtMAE(event.validation_mae)(event) is False
    assert StopAtMAE(0)(event)
    with pytest.raises(ValueError, match="validation_windows"):
        StopAtMAE(1)(dataclasses.replace(event, validation_mae=None))
    _check_archive(path, fitted, panel)


def test_a_reached_target_ends_every_restart(panel, tmp_path):
    """Starting a finished script again must not train further."""
    path = tmp_path / "state.npz"
    first = _recipe().fit(panel, callbacks=[lambda event: event.epoch < 3])
    target = min(first.training.validation_mae)
    fits = [
        _recipe().fit(
            panel,
            checkpoint=path,
            resume="auto",
            callbacks=[StopAtMAE(target)],
        )
        for _ in range(3)
    ]
    assert fits[0].training.epochs_run == 3
    assert fits[0].training.stopped_by == "callback"
    assert fits[2].training == fits[1].training == fits[0].training
    lower = _recipe().fit(
        panel, checkpoint=path, resume=True, callbacks=[StopAtMAE(0)]
    )
    assert lower.training.epochs_run == 6


def test_observer_reads_only_best(panel, tmp_path):
    """The archive tracks strict improvements even below the patience delta."""
    path = tmp_path / "serving.npz"
    recipe = _recipe()
    seen = []

    def inspect(event):
        model = forecast.load_neural(path)
        seen.append(model.predict(panel, horizon=2))
        assert event.stale_epochs == event.epoch - 1
        pd.testing.assert_frame_equal(seen[-1], seen[event.best_epoch - 1])

    fitted = recipe.fit_from_dataset(
        recipe.training_dataset(panel),
        best_checkpoint=path,
        callbacks=[inspect],
    )
    assert len(seen) == 6
    assert any(not seen[0].equals(item) for item in seen[1:])
    _check_archive(path, fitted, panel)


def test_observer_reads_weights_and_rates(panel, tmp_path):
    """The copies match the saved model and can't disturb the training."""
    recipe = _recipe()
    kept, events, copies = [], [], []

    def inspect(event):
        kept.append(event.weights())
        copies.append(copy.copy(event))
        for values in event.weights().values():
            values += 1
        events.append(event)

    model = recipe.fit(panel, callbacks=[inspect])
    assert model.training == recipe.fit(panel).training
    path = tmp_path / "model.npz"
    model.save(path)
    assert tuple(kept[0]) == model.parameter_names
    with np.load(path) as arrays:
        for name, values in kept[model.training.best_epoch - 1].items():
            np.testing.assert_array_equal(values, arrays[name])
    assert any((kept[0][name] != kept[1][name]).any() for name in kept[0])
    for name, values in copies[0].weights().items():
        np.testing.assert_array_equal(values, kept[0][name])
    first = events[0]
    assert first.learning_rates == (0.01,) * first.minibatches
    assert dataclasses.asdict(first).keys() == {
        field.name for field in dataclasses.fields(first)
    }
    for event in (first, dataclasses.replace(first, epoch=1)):
        with pytest.raises(ValueError, match="weights of epoch 1 are gone"):
            event.weights()


def test_write_failure(panel, tmp_path, monkeypatch):
    """A failed write leaves the previous archive complete and usable."""
    path = tmp_path / "best.npz"
    recipe = _recipe()
    current = []

    def broken(*args):
        with open(args[-1], "wb") as handle:
            handle.write(b"interrupted")
        raise OSError("storage full")

    def interrupt(event):
        current.append(event)
        monkeypatch.setattr(_neural_best.pooled, "save_weights", broken)

    with pytest.raises(OSError, match="storage full"):
        recipe.fit(panel, best_checkpoint=path, callbacks=[interrupt])
    assert len(current) >= 1
    assert len(list(tmp_path.iterdir())) == 1
    monkeypatch.undo()
    previous = recipe.fit(panel, callbacks=[lambda _: False])
    _check_archive(path, previous, panel)


def test_best_is_saved_on_disks_without_hard_links(
    panel, tmp_path, monkeypatch
):
    """USB sticks and network folders refuse links."""

    def refuse(source, path):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported", path)

    monkeypatch.setattr(os, "link", refuse)
    path = tmp_path / "best.npz"
    fitted = _recipe().fit(panel, best_checkpoint=path)
    _check_archive(path, fitted, panel)
    assert list(tmp_path.iterdir()) == [path]


def test_observer_failure_and_resume(panel, tmp_path):
    """Both states remain usable after the reporting service fails."""
    recipe = _recipe()
    recovery = tmp_path / "state.npz"
    live = tmp_path / "best.npz"
    resumed = tmp_path / "resumed.npz"
    last = tmp_path / "final.npz"
    expected = recipe.fit(panel)

    def fail(event):
        if event.epoch == 2:
            raise RuntimeError("observer failed")

    with pytest.raises(RuntimeError, match="observer failed"):
        recipe.fit(
            panel, checkpoint=recovery, best_checkpoint=live, callbacks=[fail]
        )
    previous = recipe.fit(panel, callbacks=[lambda event: event.epoch < 2])
    _check_archive(live, previous, panel)
    events = []
    result = recipe.fit(
        panel,
        checkpoint=recovery,
        resume=True,
        best_checkpoint=resumed,
        callbacks=[events.append],
    )
    assert [event.epoch for event in events] == [3, 4, 5, 6]
    assert result.training == expected.training
    _check_archive(resumed, expected, panel)
    recipe.fit(panel, checkpoint=recovery, resume=True, best_checkpoint=last)
    _check_archive(last, expected, panel)


def test_fine_tune(panel, tmp_path):
    """The archive also retains feature roles and the later release cutoff."""
    panel["size"] = (panel.unique_id == "b").astype(float)
    parent = _recipe(0).fit(panel[panel.ds.dt.day < 14], static=["size"])
    path = tmp_path / "next.npz"
    fitted = parent.fine_tune(
        panel,
        epochs=3,
        validation_windows=1,
        new_only=True,
        best_checkpoint=path,
    )
    assert fitted.cutoff > parent.cutoff
    _check_archive(path, fitted, panel)


def test_bad_destinations_and_missing_validation(panel, tmp_path):
    """No request may overwrite an unrelated file or rank missing scores."""
    path = tmp_path / "checkpoint"
    with pytest.raises(ValueError, match="must differ"):
        _recipe().fit(panel, best_checkpoint=path, checkpoint=path)
    with pytest.raises(FileNotFoundError):
        _recipe().fit(panel, best_checkpoint=path / "missing")
    with pytest.raises(ValueError, match="validation_windows"):
        _recipe(0).fit(panel, best_checkpoint=path)
    with pytest.raises(ValueError, match="validation_windows"):
        _recipe(0).fit(panel, callbacks=[StopAtMAE(100)])
    assert not path.exists()
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        _recipe().fit(panel, best_checkpoint=path)
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "target", [-1, None, "5", True, np.timedelta64(2, "D"), np.inf, np.nan]
)
def test_invalid_threshold(target):
    """Only finite nonnegative numeric validation targets are allowed."""
    with pytest.raises(ValueError, match="threshold"):
        StopAtMAE(target)
