# SPDX-License-Identifier: SUL-1.0
"""Checks schedule timing, loss reports and exact training continuation."""

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.joint_neural import joint_neural, load_joint_neural
from falak_ml.forecast.neural_training import Epoch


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


@pytest.mark.parametrize("kind", ["single", "pooled", "joint"])
def test_resume_on_plateau(kind, panel, tmp_path):
    """A stop at a reduction boundary must restore the reduced rate."""
    if kind == "single":
        panel = panel.iloc[:20]
    elif kind == "pooled":
        panel = panel.iloc[3:]
    factory = joint_neural if kind == "joint" else forecast.neural
    recipe = factory(
        context=4,
        hidden_size=4,
        batch_size=8,
        epochs=6,
        learning_rate=0.01,
        validation_windows=2,
        lr_schedule="plateau",
        lr_period=2,
        min_delta=1e6,
        min_lr=0.003,
    )
    expected = recipe.fit(panel)
    path = tmp_path / "state.npz"
    events = []

    def stop(event: Epoch):
        assert path.exists()
        return event.epoch < 3

    initial = recipe.fit(
        panel, checkpoint=path, callbacks=[stop, events.append]
    )
    assert initial.training.epochs_run == len(events) == 3
    actual = recipe.fit(
        panel, checkpoint=path, resume=True, callbacks=[events.append]
    )
    report = actual.training
    assert report == expected.training
    assert report.learning_rates == (0.01, 0.01, 0.01, 0.005, 0.005, 0.003)
    assert [e.epoch for e in events] == list(range(1, 7))
    assert [e.best_epoch for e in events] == [
        1 + np.argmin(report.validation_mae[:n]) for n in range(1, 7)
    ]
    assert tuple(e.learning_rate for e in events) == report.learning_rates
    assert tuple(e.train_loss for e in events) == report.train_loss
    assert np.isfinite(report.train_loss).all()
    assert tuple(e.validation_mae for e in events) == report.validation_mae
    with pytest.raises(dataclasses.FrozenInstanceError):
        events[0].epoch = 0
    saved = tmp_path / "model.npz"
    actual.save(saved)
    if kind == "joint":
        loaded = load_joint_neural(saved)
        assert loaded.training == report
    else:
        loaded = forecast.load_neural(saved)
    assert loaded.recipe == actual.recipe
    pd.testing.assert_frame_equal(
        loaded.predict(panel, horizon=2), expected.predict(panel, horizon=2)
    )


@pytest.mark.parametrize(
    "policy, rates",
    [
        ("step", [0.01, 0.01, 0.005, 0.005, 0.003]),
        ("cosine", [0.01, 0.0065, 0.003, 0.003, 0.003]),
    ],
)
def test_rate_controls_updates(policy, rates, panel):
    """Check real optimizer rates and the final network against a fixed rate."""
    events = []
    constant = forecast.neural(context=4, epochs=5, learning_rate=0.01)
    recipe = dataclasses.replace(
        constant, lr_schedule=policy, lr_period=2, min_lr=0.003
    )
    model = recipe.fit(panel, callbacks=[events.append])
    assert model.training.learning_rates == pytest.approx(rates)
    assert all(
        e.validation_mae is None and e.epoch == e.best_epoch for e in events
    )
    baseline = constant.fit(panel)
    assert not np.allclose(
        model.predict(panel, horizon=1).prediction,
        baseline.predict(panel, horizon=1).prediction,
    )


def test_fine_tune_parent_identity(panel, tmp_path):
    """Changing only the initial weights must invalidate the checkpoint."""
    prefix = panel[panel.ds < "2024-01-14"]
    recipe = forecast.neural(context=4, hidden_size=4, epochs=2)
    parent = recipe.fit(prefix)
    path = tmp_path / "warm.npz"
    settings = dict(
        epochs=4,
        new_only=True,
        validation_windows=1,
        lr_schedule="step",
        lr_period=2,
    )
    expected = parent.fine_tune(panel, **settings)
    parent.fine_tune(
        panel, checkpoint=path, callbacks=[lambda e: e.epoch < 2], **settings
    )
    other = recipe.fit(prefix.assign(y=-prefix.y))
    with pytest.raises(ValueError, match="Changed: the model to fine-tune"):
        other.fine_tune(panel, checkpoint=path, resume=True, **settings)
    actual = parent.fine_tune(panel, checkpoint=path, resume=True, **settings)
    assert actual.training == expected.training
    pd.testing.assert_frame_equal(
        actual.predict(panel, horizon=2), expected.predict(panel, horizon=2)
    )


def test_faulty_callback(panel, tmp_path):
    """Callbacks run after the atomic save and can be changed on resume."""
    path = tmp_path / "checkpoint.npz"
    recipe = forecast.neural(context=4, epochs=2)

    def fail(event):
        raise RuntimeError(f"interrupted at {event.epoch}")

    with pytest.raises(RuntimeError, match="interrupted at 1"):
        recipe.fit(panel, checkpoint=path, callbacks=[fail])
    model = recipe.fit(panel, checkpoint=path, resume=True)
    assert model.training == recipe.fit(panel).training


def test_legacy_resume(panel, tmp_path):
    """Earlier archives omitted training losses. Mark those entries unknown."""
    recipe = forecast.neural(context=4, epochs=2)
    path = tmp_path / "checkpoint.npz"
    first = dataclasses.replace(recipe, epochs=1)
    first.fit(panel, checkpoint=path)
    with np.load(path, allow_pickle=False) as arrays:
        original = dict(arrays)
    meta = json.loads(original["metadata"].item())
    del meta["losses"]
    original["metadata"] = json.dumps(meta)
    np.savez(path, **original)
    resumed = recipe.fit(panel, checkpoint=path, resume=True)
    expected = recipe.fit(panel)
    assert resumed.training.train_loss == (
        None,
        expected.training.train_loss[1],
    )
    assert resumed.training.learning_rates == expected.training.learning_rates
    pd.testing.assert_frame_equal(
        resumed.predict(panel, horizon=1), expected.predict(panel, horizon=1)
    )
    meta["losses"] = ["bad"]
    original["metadata"] = json.dumps(meta)
    np.savez(path, **original)
    with pytest.raises(ValueError, match="checkpoint"):
        recipe.fit(panel, checkpoint=path, resume=True)


def test_legacy_joint_archive(panel, tmp_path):
    """Previously saved joint models can be loaded with the same predictions."""
    model = joint_neural(context=4, epochs=1).fit(panel)
    path = tmp_path / "joint.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    config = json.loads(arrays.pop("metadata").item())
    del arrays["checksum"]
    for key in ("lr_schedule", "lr_period", "lr_factor", "min_lr"):
        del config["recipe"][key]
    for key in ("learning_rates", "train_loss"):
        del config["training"][key]
    metadata = json.dumps(config)
    digest = hashlib.sha256(metadata.encode())
    for key, array in sorted(arrays.items()):
        digest.update(json.dumps([key, array.shape, array.dtype.str]).encode())
        digest.update(array.tobytes())
    np.savez(path, metadata=metadata, checksum=digest.hexdigest(), **arrays)
    loaded = load_joint_neural(path)
    assert loaded.recipe == model.recipe
    assert loaded.training.train_loss == loaded.training.learning_rates == ()
    pd.testing.assert_frame_equal(
        loaded.predict(panel, horizon=1), model.predict(panel, horizon=1)
    )


def test_scheduled_onnx(panel, tmp_path):
    """Training-only options must survive rebuilding a portable model."""
    for module in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    model = forecast.neural(
        "nlinear",
        context=4,
        calendar=False,
        epochs=2,
        lr_schedule="cosine",
        lr_period=3,
    ).fit(panel)
    path = tmp_path / "point.onnx"
    forecast.export_onnx(model, path, horizon=1)
    portable = forecast.load_onnx(path)
    pd.testing.assert_frame_equal(
        portable.predict(panel),
        model.predict(panel, horizon=1),
        rtol=1e-4,
        atol=1e-5,
    )


def test_numpy_booleans_from_callbacks(panel):
    """A comparison of NumPy numbers answers like one of Python numbers."""
    recipe = forecast.neural(context=4, epochs=3)
    model = recipe.fit(panel, callbacks=[lambda e: np.float64(e.epoch) < 2])
    assert model.training.epochs_run == 2


@pytest.mark.parametrize("callbacks", [None, [3], "stop", [lambda _: 1]])
def test_invalid_observers(panel, callbacks):
    with pytest.raises(ValueError, match="callback"):
        forecast.neural(context=4, epochs=1).fit(panel, callbacks=callbacks)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr_schedule": "unknown"},
        {"lr_schedule": "plateau"},
        {"lr_period": 2},
        {"lr_factor": 0.1},
        {"lr_schedule": "step", "lr_period": True},
        {"lr_schedule": "step", "lr_factor": 1},
        {"lr_schedule": "step", "lr_factor": False},
        {"lr_schedule": "step", "lr_factor": np.nan},
        {"lr_schedule": "cosine", "lr_factor": 0.9},
        {"lr_schedule": "cosine", "min_lr": 0.003},
        {"lr_schedule": "cosine", "min_lr": -1},
        {"lr_schedule": "cosine", "min_lr": np.nan},
        {"lr_schedule": "cosine", "min_lr": True},
    ],
)
def test_invalid_schedule(kwargs):
    with pytest.raises(ValueError):
        forecast.neural(**kwargs)
