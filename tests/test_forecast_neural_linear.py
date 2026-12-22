# SPDX-License-Identifier: SUL-1.0
"""Verifies DLinear smoothing, linear initialization and retraining."""

import dataclasses
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    steps = np.arange(40)
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2025-01-01", periods=len(steps)),
            "y": steps % 7 + steps / 5,
        }
    )


@pytest.mark.parametrize(
    "model, name, value",
    [
        ("dlinear", "kernel_size", False),
        ("dlinear", "kernel_size", 2.0),
        ("dlinear", "kernel_size", 0),
        ("dlinear", "kernel_size", 26),
        ("dlinear", "dilation_base", 2),
        ("nlinear", "kernel_size", 1),
        ("nlinear", "const_init", 1),
        ("tcn", "const_init", True),
    ],
)
def test_invalid_controls(model, name, value):
    with pytest.raises(ValueError, match=name):
        forecast.neural(model, context=4, **{name: value})


@pytest.mark.parametrize(
    "name, kernel, expected",
    [
        ("nlinear", None, None),
        ("dlinear", 1, [1, 3, 5, 7]),
        ("dlinear", 3, [5 / 3, 3, 5, 19 / 3]),
        ("dlinear", 4, [2.5, 4, 5.5, 6.5]),
        ("dlinear", None, [11 / 5, 17 / 5, 23 / 5, 29 / 5]),
    ],
)
def test_mean_and_trend(name, kernel, expected):
    torch = pytest.importorskip("torch")
    blocks = importlib.import_module("falak_ml.forecast._neural_blocks")

    recipe = forecast.neural(
        name, context=4, block_size=4, const_init=True, kernel_size=kernel
    )
    network = blocks.Linear(recipe, covariates=0)
    history = torch.tensor([1.0, 3.0, 5.0, 7.0]).reshape(1, 4, 1)
    future = torch.empty((1, 4, 0))
    with torch.no_grad():
        torch.testing.assert_close(
            network(history, future), torch.full((1, 4), 4.0)
        )
        if expected is not None:
            network.project.weight.zero_()
            torch.nn.init.eye_(network.trend.weight)
            torch.testing.assert_close(
                network(history, future),
                torch.tensor([expected], dtype=torch.float32),
            )


@pytest.mark.parametrize("name", ["dlinear", "nlinear"])
def test_train_resume_and_transfer(tmp_path, name):
    pytest.importorskip("torch")
    data = _data()
    history = data.iloc[:-5]
    recipe = forecast.neural(
        name,
        context=8,
        block_size=3,
        kernel_size=4 if name == "dlinear" else None,
        const_init=True,
        calendar=False,
        epochs=1,
        likelihood="gaussian",
    )
    path = tmp_path / "linear.npz"
    recipe.fit(history, checkpoint=path)
    extended = dataclasses.replace(recipe, epochs=2)
    with pytest.raises(ValueError):
        dataclasses.replace(extended, const_init=False).fit(
            history, checkpoint=path, resume=True
        )
    model = extended.fit(history, checkpoint=path, resume=True)
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == extended

    def samples(trained):
        return trained.predict_samples(
            history, horizon=5, num_samples=6, seed=44
        )

    expected = samples(extended.fit(history))
    pd.testing.assert_frame_equal(samples(loaded), expected, check_exact=True)
    updated = loaded.fine_tune(data, new_only=True)
    other = data.assign(unique_id="other")
    transferred = updated.fine_tune(other)
    result = transferred.predict(other, horizon=4)
    assert set(result.unique_id) == {"other"}
    assert np.isfinite(result.prediction).all()
    pd.testing.assert_frame_equal(samples(loaded), expected, check_exact=True)


@pytest.mark.parametrize("name", ["dlinear", "nlinear"])
def test_legacy_archive(tmp_path, name):
    pytest.importorskip("torch")
    data = _data()
    model = forecast.neural(name, context=7, epochs=1).fit(data)
    path = tmp_path / "legacy.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    metadata = json.loads(weights["metadata"].item())
    del metadata["recipe"]["const_init"]
    np.savez(path, **{**weights, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=3),
        loaded.predict(data, horizon=3),
        check_exact=True,
    )
