# SPDX-License-Identifier: SUL-1.0
"""Trains on several processes without a GPU and compares with one."""

import dataclasses
import os
import pathlib
import time
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from falak_ml.forecast import _devices
from falak_ml.forecast import _neural_collective
from falak_ml.forecast import _neural_custom
from falak_ml.forecast import _neural_replica


def _panel(series=3, periods=26):
    index = np.arange(periods)
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"s{number}",
                "ds": pd.date_range("2025", periods=periods),
                "y": np.sin(index / 4 + number) + index / 5,
                "weight": index + 1.0 + number,
            }
        )
        for number in range(series)
    ]
    return pd.concat(frames, ignore_index=True)


def _recipe(architecture="dlinear", **options):
    settings = {
        "context": 6,
        "block_size": 2,
        "epochs": 3,
        "batch_size": 5,
        "validation_windows": 1,
        "seed": 72,
    }
    return forecast.neural(architecture, **(settings | options))


def _spread(recipe, count=2):
    return dataclasses.replace(recipe, devices=count, device="cpu")


def _check_equal(one, many, panel, rtol=1e-4):
    assert one.training.epochs_run == many.training.epochs_run
    assert one.training.best_epoch == many.training.best_epoch
    for name in ("train_loss", "validation_mae", "learning_rates"):
        np.testing.assert_allclose(
            getattr(one.training, name),
            getattr(many.training, name),
            rtol=rtol,
        )
    pd.testing.assert_frame_equal(
        one.predict(panel, horizon=3),
        many.predict(panel, horizon=3),
        rtol=rtol,
    )


@pytest.mark.parametrize(
    ("options", "count"),
    [
        # 51 windows in batches of 5 leave one process without work.
        ({"accumulate_grad_batches": 3}, 2),
        # The last block of N-BEATS has layers without a gradient.
        ({"architecture": "nbeats", "hidden_size": 8, "patience": 1}, 3),
    ],
)
def test_several_processes_match_one(options, count):
    panel = _panel()
    recipe = _recipe(**options)
    one = recipe.fit(panel, sample_weight="weight")
    many = _spread(recipe, count).fit(panel, sample_weight="weight")
    _check_equal(one, many, panel)


def test_callbacks_run_here_and_stop_every_process(tmp_path, monkeypatch):
    # A file that shadows a standard module must not be imported.
    pathlib.Path(tmp_path, "queue.py").write_bytes(b"raise SystemExit(3)")
    monkeypatch.chdir(tmp_path)
    panel = _panel()
    seen = []

    def watch(event):
        seen.append((os.getpid(), event.epoch))
        weights.append(event.weights())
        events.append(event)
        return event.epoch < 2

    weights, events = [], []
    recipe = _recipe(epochs=9)
    many = _spread(recipe).fit(panel, callbacks=[watch])
    many.save(tmp_path / "model.npz")
    with np.load(tmp_path / "model.npz") as arrays:
        for name, values in weights[many.training.best_epoch - 1].items():
            np.testing.assert_array_equal(values, arrays[name])
    with pytest.raises(ValueError, match="weights of epoch 2 are gone"):
        events[-1].weights()
    assert seen == [(os.getpid(), 1), (os.getpid(), 2)]
    one = recipe.fit(panel, callbacks=[lambda event: event.epoch < 2])
    _check_equal(one, many, panel)


def test_resume_and_saved_model_match_one_device(tmp_path):
    panel = _panel()
    recipe = _recipe(epochs=4)
    state = tmp_path / "state.npz"
    best = tmp_path / "best.npz"
    dataclasses.replace(recipe, epochs=2).fit(panel, checkpoint=state)
    many = _spread(recipe).fit(
        panel, checkpoint=state, resume=True, best_checkpoint=best
    )
    _check_equal(recipe.fit(panel), many, panel)
    many.save(tmp_path / "model.npz")
    for path in (best, tmp_path / "model.npz"):
        pd.testing.assert_frame_equal(
            forecast.load_neural(path).predict(panel, horizon=2),
            many.predict(panel, horizon=2),
        )


def test_dropout_continues_exactly(tmp_path):
    """Two calls draw the same masks as one."""
    recipe = _spread(_recipe("gru", epochs=2, hidden_size=4, dropout=0.3))
    state = tmp_path / "state.npz"
    expected = recipe.fit(_panel())
    dataclasses.replace(recipe, epochs=1).fit(_panel(), checkpoint=state)
    resumed = recipe.fit(_panel(), checkpoint=state, resume=True)
    assert resumed.training == expected.training


def test_a_reached_target_ends_a_restart(tmp_path):
    """The processes know the target although the callbacks run here."""
    recipe = _recipe(epochs=2)
    state = tmp_path / "state.npz"
    first = dataclasses.replace(recipe, epochs=1)
    first = first.fit(_panel(), checkpoint=state)
    again = _spread(recipe).fit(
        _panel(),
        checkpoint=state,
        resume=True,
        callbacks=[forecast.StopAtMAE(100)],
    )
    assert again.training.stopped_by == "callback"
    assert again.training.validation_mae == first.training.validation_mae


@dataclasses.dataclass
class _Trouble:
    """A loss that fails in the second training process only."""

    action: str

    def __call__(self, prediction, truth):
        if torch.distributed.is_initialized() and torch.distributed.get_rank():
            if self.action == "die":
                os.kill(os.getpid(), 9)
            raise KeyError("no such column")
        return (prediction - truth).abs()


@pytest.mark.parametrize(
    ("action", "error", "message"),
    [
        ("raise", KeyError, "no such column"),
        ("die", RuntimeError, r"stopped early \(signal 9, often a sign"),
    ],
)
def test_one_failing_process_ends_the_fit(action, error, message):
    options = forecast.TrainingOptions(loss=_Trouble(action))
    started = time.monotonic()
    with pytest.raises(error, match=message):
        _spread(_recipe(epochs=500)).fit(_panel(), training_options=options)
    assert time.monotonic() - started < 40


def test_dropout_repeats_and_differs_between_devices():
    recipe = _spread(_recipe("mlp", hidden_size=8, dropout=0.4, epochs=1))
    first = recipe.fit(_panel())
    again = recipe.fit(_panel())
    assert first.training == again.training

    masks = []
    with mock.patch.object(_neural_replica, "dist") as group:
        group.get_world_size.return_value = 2
        for rank, epoch in ((0, 0), (1, 0), (0, 1)):
            group.get_rank.return_value = rank
            team = _neural_replica.Replica()
            session = mock.Mock(recipe=recipe, network=torch.nn.Linear(1, 1))
            team.prepare(session, *[None] * 6)
            masks.append(torch.rand(8, generator=session.masks(epoch)))
    assert len({tuple(mask.tolist()) for mask in masks}) == 3


def test_devices_are_named_or_explained():
    assert _devices.names("auto", "all", 3) == ["cuda:0", "cuda:1", "cuda:2"]
    assert _devices.names("cuda", 2, 3) == ["cuda:0", "cuda:1"]
    assert _devices.names("auto", "all", 1) == ["cuda"]
    assert _devices.names("cpu", 2, 3) == ["cpu", "cpu"]
    assert _devices.names("auto", 1, 0) == ["cpu"]
    with pytest.warns(UserWarning, match="found no NVIDIA GPU"):
        assert _devices.names("auto", "all", 0) == ["cpu"]
    with pytest.raises(ValueError, match="needs 4 NVIDIA GPUs.*has only 3"):
        _devices.names("auto", 4, 3)
    with pytest.raises(ValueError, match="has none.*device='cpu' to use 2"):
        _recipe(devices=2).fit(_panel())


def test_a_process_sees_only_its_own_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert not _devices.alone("cpu")
    assert _devices.alone("cuda:1") == {"CUDA_VISIBLE_DEVICES": "1"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,GPU-7")
    assert _devices.alone("cuda:1") == {"CUDA_VISIBLE_DEVICES": "GPU-7"}


@pytest.mark.parametrize("devices", [0, -1, 1.5, True, "two"])
def test_device_counts_are_checked(devices):
    with pytest.raises(ValueError, match="'all' or a positive number"):
        _recipe(devices=devices)


def test_unsupported_combinations_are_named():
    with pytest.raises(ValueError, match="either devices or distributed"):
        _neural_collective.Team.check(_spread(_recipe()), "cpu")
    with pytest.raises(ValueError, match="trains on one device"):
        forecast.joint_neural("gru", devices="all")


def test_one_device_leaves_saved_settings_unchanged():
    recipe = _recipe()
    assert recipe.device == "cpu"
    assert "devices" not in _neural_custom.metadata(recipe)
    assert _neural_custom.metadata(_spread(recipe))["devices"] == 2
