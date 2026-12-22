# SPDX-License-Identifier: SUL-1.0
"""Tests neural point losses, optimizer settings and capped training."""

import dataclasses
import importlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.mark.parametrize(
    "key, value",
    [
        ("loss", "other"),
        ("optimizer", "other"),
        ("gradient_clip", 0),
        ("gradient_clip", False),
        ("weight_decay", -1),
        ("weight_decay", np.inf),
        ("max_batches_per_epoch", 1.5),
        ("max_batches_per_epoch", 0),
    ],
)
def test_invalid_optimization(key, value):
    """Rejects invalid parameters before loading an optional backend."""
    with pytest.raises(ValueError, match=key):
        forecast.neural("mlp", **{key: value})


@pytest.mark.parametrize(
    ("architecture", "likelihood"),
    [("deepar", None), ("tft", "gaussian"), ("mlp", "quantile")],
)
def test_conflicting_losses(architecture, likelihood):
    """A point loss cannot silently replace pinball or likelihood training."""
    with pytest.raises(ValueError, match="point"):
        forecast.neural(architecture, likelihood=likelihood, loss="mae")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (None, [0.125, 1.5]),
        ("smooth_l1", [0.125, 1.5]),
        ("mae", [0.5, 2]),
        ("mse", [0.25, 4]),
    ],
)
def test_point_loss(name, expected):
    """Checks losses by hand with two lead errors of -0.5 and 2."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_backend")
    factory = importlib.import_module("falak_ml.forecast._neural_factory")
    network = factory.make(forecast.neural("mlp", context=2, block_size=2), 0)
    network.layout = (0, 0)
    for parameter in network.parameters():
        torch.nn.init.zeros_(parameter)
    targets = torch.tensor([[0.0, 2.0, 1.5, 4.0]])
    # pylint: disable-next=protected-access
    losses = module._loss(2, network, targets, torch.zeros(1, 4, 0), name)
    np.testing.assert_allclose(losses.detach().numpy(), [expected])


@pytest.mark.parametrize("optimizer", ["adam", "adamw"])
def test_capped_training_resumes(optimizer, tmp_path):
    """Checks the update count and replay with nondefault training options."""
    pytest.importorskip("torch")
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=40),
            "unique_id": "a",
            "y": np.arange(40) % 7,
        }
    )
    future = frame.iloc[-4:][["ds", "unique_id"]]
    history = frame.iloc[:-4]
    options = forecast.neural(
        "mlp",
        context=5,
        block_size=2,
        epochs=3,
        batch_size=4,
        loss="mae",
        optimizer=optimizer,
        weight_decay=0.02,
        gradient_clip=0.05,
        max_batches_per_epoch=2,
    )
    path = tmp_path / "training.npz"
    dataclasses.replace(options, epochs=1).fit(history, checkpoint=path)
    other = dataclasses.replace(options, gradient_clip=0.1)
    with pytest.raises(ValueError, match="checkpoint"):
        other.fit(history, checkpoint=path, resume=True)
    resumed = options.fit(history, checkpoint=path, resume=True)
    with np.load(path, allow_pickle=False) as archive:
        steps = {
            archive[key].item()
            for key in archive.files
            if key.endswith(".step")
        }
        assert steps == {6}
    result = resumed(history, future, freq="D")
    control = options.fit(history)
    pd.testing.assert_frame_equal(result, control(history, future, freq="D"))
    target = tmp_path / "model.npz"
    resumed.save(target)
    assert forecast.load_neural(target).recipe == options
