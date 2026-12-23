# SPDX-License-Identifier: SUL-1.0
"""Tests the linear path from past values to GRU, LSTM and RNN forecasts."""

import importlib
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_NAMES = ("gru", "lstm", "rnn")
_SIZES = dict(context=7, block_size=3, hidden_size=8)


def _module(name):
    return importlib.import_module(f"falak_ml.forecast.{name}")


def _seasonal(series=5, years=8):
    """Repeats a random pattern of 12 values per series, with small noise."""
    rng = np.random.default_rng(0)
    patterns = np.tile(rng.normal(size=(series, 12)), years)
    values = 20 + 4 * patterns + rng.normal(scale=0.2, size=patterns.shape)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(list("abcde")[:series], 12 * years),
            "ds": np.tile(
                pd.date_range("2025-01-01", periods=12 * years), series
            ),
            "y": values.ravel(),
        }
    )


def _with_skip(torch, network, past, future):
    """Checks that training starts without a skip, then sets random weights."""
    plain = _module("_neural_blocks").Network.forward(network, past, future)
    torch.testing.assert_close(network(past, future), plain, rtol=0, atol=0)
    rng = np.random.default_rng(1)
    weight, bias = rng.normal(size=(3, 7)), rng.normal(size=3)
    network.skip.weight.copy_(torch.from_numpy(weight))
    network.skip.bias.copy_(torch.from_numpy(bias))
    return plain.numpy(), weight, bias


@pytest.mark.parametrize("name", _NAMES)
def test_every_lead_weights_every_past_value(name):
    torch = pytest.importorskip("torch")
    recipe = forecast.neural(name, **_SIZES)
    network = _module("_neural_factory").make(recipe, 2)
    past = torch.randn(5, 7, 3, generator=torch.manual_seed(0))
    future = torch.randn(5, 3, 2)
    with torch.no_grad():
        plain, weight, bias = _with_skip(torch, network, past, future)
        expected = plain + past[:, :, 0].numpy() @ weight.T + bias
        for leads in (3, 2):
            np.testing.assert_allclose(
                network(past, future[:, :leads]),
                expected[:, :leads],
                rtol=1e-4,
                atol=1e-5,
            )


def test_joint_targets_share_the_map():
    torch = pytest.importorskip("torch")
    recipe = forecast.joint_neural("gru", **_SIZES).recipe
    network = _module("_joint_neural_backend").network(recipe, 2, 1)
    past = torch.randn(5, 7, 5, generator=torch.manual_seed(0))
    future = torch.randn(5, 3, 1)
    with torch.no_grad():
        expected, weight, bias = _with_skip(torch, network, past, future)
        linear = np.einsum("bts,lt->bls", past[:, :, :2], weight)
        # Two means, then three covariance values that keep their decoder.
        assert expected.shape == (5, 3, 5)
        expected[:, :, :2] += linear + bias[:, None]
        np.testing.assert_allclose(
            network(past, future), expected, rtol=1e-4, atol=1e-5
        )


@pytest.mark.parametrize("name", _NAMES)
def test_learns_a_season_that_a_small_state_misses(name):
    pytest.importorskip("torch")
    data = _seasonal()
    last = data.ds >= data.ds.max() - pd.Timedelta(11, "D")
    errors = []
    for options in ({}, {"linear_skip": False}):
        recipe = forecast.neural(
            name, context=24, block_size=12, calendar=False, **options
        )
        rows = recipe.fit(data[~last]).predict(data[~last], horizon=12)
        merged = rows.merge(data, on=["unique_id", "ds"])
        errors.append((merged.prediction - merged.y).abs().mean())
    assert errors[0] < 0.7 * errors[1]


def test_older_neural_files_keep_their_network(tmp_path):
    pytest.importorskip("torch")
    data = _seasonal(2, 3)
    recipe = forecast.neural("gru", epochs=1, linear_skip=False, **_SIZES)
    model = recipe.fit(data)
    model.save(tmp_path / "old.npz")
    with np.load(tmp_path / "old.npz") as archive:
        saved = json.loads(archive["metadata"].item())["recipe"]
    # Older files, checkpoints and pickled recipes don't have the option.
    assert "linear_skip" not in saved
    assert _module("_neural_windows").Recipe.linear_skip is False
    loaded = forecast.load_neural(tmp_path / "old.npz")
    assert loaded.recipe == recipe
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=4),
        model.predict(data, horizon=4),
        check_exact=True,
    )


def test_older_joint_files_keep_their_network(tmp_path):
    pytest.importorskip("torch")
    data = _seasonal(2, 3)
    path = tmp_path / "joint.npz"
    recipe = forecast.joint_neural("gru", epochs=1, linear_skip=False, **_SIZES)
    model = recipe.fit(data)
    model.save(path)
    with np.load(path) as archive:
        arrays = {k: archive[k] for k in archive if k != "checksum"}
    metadata = json.loads(arrays.pop("metadata").item())
    del metadata["recipe"]["linear_skip"]
    metadata = json.dumps(metadata)
    archive = _module("_joint_neural_archive")
    # pylint: disable-next=protected-access
    checksum = archive._checksum(metadata, arrays)
    np.savez(path, metadata=metadata, checksum=checksum, **arrays)
    loaded = forecast.load_joint_neural(path)
    assert loaded.recipe == model.recipe
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=4),
        model.predict(data, horizon=4),
        check_exact=True,
    )


# The exporter of PyTorch warns about its own future changes.
@pytest.mark.filterwarnings("ignore")
def test_older_onnx_files_keep_their_network(tmp_path):
    pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    data = _seasonal(2, 3)
    path = tmp_path / "old.onnx"
    recipe = forecast.neural("gru", epochs=1, linear_skip=False, **_SIZES)
    model = recipe.fit(data)
    forecast.export_onnx(model, path, horizon=3)
    graph = onnx.load(path)
    entry = next(p for p in graph.metadata_props if p.key == "falak_ml")
    metadata = json.loads(entry.value)
    del metadata["recipe"]["linear_skip"]
    entry.value = json.dumps(metadata)
    onnx.save(graph, path)
    portable = forecast.load_onnx(path)
    assert portable.recipe == recipe
    pd.testing.assert_frame_equal(
        portable.predict(data),
        model.predict(data, horizon=3),
        rtol=1e-4,
        atol=1e-5,
    )
