# SPDX-License-Identifier: SUL-1.0
"""Checks that neural forecasts use the averaged weights of late updates."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _frame(length: int = 40) -> pd.DataFrame:
    """Returns two series with a weekly shape and noise."""
    noise = np.random.default_rng(1).normal(size=(2, length))
    days = np.arange(length)
    values = np.stack([days % 7 + noise[0], 90 - days % 5 + noise[1]])
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], length),
            "ds": list(pd.date_range("2024-01-01", periods=length)) * 2,
            "y": values.ravel(),
        }
    )


def _recipe(build=forecast.neural, **settings):
    options = dict(context=6, block_size=3, hidden_size=4, epochs=12)
    return build("mlp", **{**options, **settings})


def _weights(model, folder) -> list[np.ndarray]:
    """Reads the network from the archive that a user would keep."""
    path = folder / "model.npz"
    model.save(path)
    with np.load(path) as archive:
        arrays = [archive[key] for key in archive.files]
    # The recipe and its checksum are single strings.
    return [array for array in arrays if array.ndim]


def _copy(optimizer) -> list[np.ndarray]:
    parameters = optimizer.param_groups[0]["params"]
    return [value.detach().numpy().copy() for value in parameters]


@pytest.fixture(name="updates")
def _updates():
    """Records the weights right after each optimizer update."""
    optimizer = pytest.importorskip("torch.optim.optimizer")
    weights = []

    def record(used, *_):
        weights.append(_copy(used))

    handle = optimizer.register_optimizer_step_post_hook(record)
    yield weights
    handle.remove()


def _average(updates: list) -> list[np.ndarray]:
    """Repeats the average with NumPy in double precision."""
    mean = [value.astype(float) for value in updates[0]]
    for count, weights in enumerate(updates[1:], start=1):
        keep = min(0.99, count / (count + 10))
        mean = [keep * a + (1 - keep) * b for a, b in zip(mean, weights)]
    return mean


def _assert_same(actual: list, expected: list) -> None:
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected):
        np.testing.assert_allclose(left, right, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "count,settings",
    [
        (1, dict(epochs=1)),
        (12, dict(epochs=12)),
        # Beyond 991 updates the average keeps its length.
        (1280, dict(epochs=20, batch_size=1)),
    ],
)
def test_forecasts_average_the_late_updates(updates, count, settings, tmp_path):
    """The average grows with the training up to a fixed length."""
    model = _recipe(**settings).fit(_frame())
    assert len(updates) == count
    _assert_same(_weights(model, tmp_path), _average(updates))


def test_custom_optimizer_and_joint_model_average(updates, tmp_path):
    """The average doesn't depend on the optimizer or the kind of model."""
    torch = pytest.importorskip("torch")

    def descend(parameters, *, lr, weight_decay):
        return torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay)

    options = forecast.TrainingOptions(optimizer=descend)
    model = _recipe().fit(_frame(), training_options=options)
    _assert_same(_weights(model, tmp_path), _average(updates))
    updates.clear()
    model = _recipe(forecast.joint_neural).fit(_frame())
    _assert_same(_weights(model, tmp_path), _average(updates))


@pytest.mark.parametrize("build", [forecast.neural, forecast.joint_neural])
def test_validation_scores_the_weights_that_forecast(build, tmp_path):
    """Selection sees the average, and the best epoch keeps its average."""
    pytest.importorskip("torch")
    data = _frame()
    settings = dict(batch_size=8, max_batches_per_epoch=2)
    model = _recipe(build, validation_windows=1, **settings).fit(data)
    split = data.ds.max() - pd.Timedelta(2, "D")
    known = data[data.ds < split]
    frozen = _recipe(build, **settings).fit(known)
    truth = data[data.ds >= split].merge(frozen.predict(known, horizon=3))
    assert model.training.validation_mae[-1] == pytest.approx(
        (truth.y - truth.prediction).abs().mean()
    )
    settings["epochs"] = model.training.best_epoch
    selected = _recipe(build, **settings).fit(known)
    _assert_same(_weights(model, tmp_path), _weights(selected, tmp_path))


@pytest.mark.parametrize("build", [forecast.neural, forecast.joint_neural])
def test_scoring_leaves_the_training_alone(build, updates):
    """Each update starts from the weights of the one before."""
    starts = []

    def record(used, *_):
        starts.append(_copy(used))

    optimizer = pytest.importorskip("torch.optim.optimizer")
    handle = optimizer.register_optimizer_step_pre_hook(record)
    _recipe(build, validation_windows=1).fit(_frame())
    handle.remove()
    for before, after in zip(starts[1:], updates):
        for left, right in zip(before, after):
            np.testing.assert_array_equal(left, right)


def test_checkpoint_of_an_earlier_version(updates, tmp_path):
    """It has no averages, and ends with the weights of the last update."""
    path = tmp_path / "training.npz"
    _recipe(epochs=5).fit(_frame(), checkpoint=path)
    with np.load(path) as archive:
        arrays = {
            key: archive[key]
            for key in archive.files
            if not key.startswith("average")
        }
    assert len(arrays) < len(np.load(path).files)
    np.savez(path, **arrays)
    model = _recipe().fit(_frame(), checkpoint=path, resume=True)
    for left, right in zip(_weights(model, tmp_path), updates[-1]):
        np.testing.assert_array_equal(left, right)
