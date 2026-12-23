# SPDX-License-Identifier: SUL-1.0
"""Tests recurrent layer depth, decoder topology and local training masks."""

import dataclasses
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DIRECT = ("gru", "lstm", "rnn")
_MODELS = _DIRECT + ("ar_gru", "deepar", "ar_rnn")


def _series(n=46, name="shop"):
    steps = np.arange(n)
    return pd.DataFrame(
        dict(
            unique_id=name,
            ds=pd.date_range("2025-01-01", periods=n),
            y=steps / 5 + np.sin(steps),
            event=steps % 3,
            known_at="2024-12-01",
        )
    )


def _recipe(name):
    direct = (
        dict(hidden_fc_sizes=[7, 4], activation="Tanh", dropout=0.1)
        if name in _DIRECT
        else {}
    )
    return forecast.neural(
        name,
        calendar=False,
        context=7,
        hidden_size=8,
        block_size=3,
        num_layers=2,
        recurrent_dropout=0.2,
        epochs=1,
        **direct,
    )


@pytest.mark.parametrize(
    "name, options, field",
    [
        ("gru", {"num_layers": 33}, "num_layers"),
        ("deepar", {"num_layers": False}, "num_layers"),
        ("lstm", {"recurrent_dropout": 0.1}, "num_layers"),
        ("tcn", {"num_layers": 2, "recurrent_dropout": 0.1}, "recurrent"),
        ("rnn", {"recurrent_dropout": np.nan}, "recurrent_dropout"),
        ("ar_gru", {"recurrent_dropout": True}, "recurrent_dropout"),
        ("gru", {"recurrent_dropout": 1.0}, "recurrent_dropout"),
        ("ar_rnn", {"hidden_fc_sizes": []}, "hidden_fc_sizes"),
        ("rnn", {"hidden_fc_sizes": [1, 0]}, "hidden_fc_sizes"),
        ("rnn", {"hidden_fc_sizes": [2] * 33}, "hidden_fc_sizes"),
        ("rnn", {"hidden_fc_sizes": 9}, "hidden_fc_sizes"),
        ("lstm", {"hidden_fc_sizes": [], "dropout": 0.3}, "dropout"),
        ("gru", {"hidden_fc_sizes": [], "activation": "relu"}, "activation"),
        ("gru", {"activation": "unknown"}, "activation"),
        ("tide", {"activation": "relu"}, "activation"),
        ("gru", {"linear_skip": 1}, "linear_skip must be a bool"),
        ("mlp", {"linear_skip": True}, "linear_skip requires gru, lstm or rnn"),
    ],
)
def test_invalid_options(name, options, field):
    with pytest.raises(ValueError, match=field):
        forecast.neural(name, **options)


@pytest.mark.parametrize("name", _DIRECT)
def test_interlayer_masks_stop_at_evaluation(name):
    torch = pytest.importorskip("torch")
    blocks = importlib.import_module("falak_ml.forecast._neural_blocks")
    masks = importlib.import_module("falak_ml.forecast._neural_dropout")
    network = blocks.Network(_recipe(name), covariates=1)
    assert [layer.out_features for layer in network.head[::2]] == [7, 4, 1]
    assert isinstance(network.head[1], torch.nn.Tanh)
    values = torch.ones(2, 7, 2)
    first, last = network.encoder.layers
    clean = last(first(values)[0])[0]
    masks.configure(network, torch.Generator().manual_seed(22))
    assert not torch.equal(network.encoder(values)[0], clean)
    network.eval()
    sampled = masks.sample(network, 99)
    torch.testing.assert_close(sampled.encoder(values)[0], clean)


def test_activation_free_decoder():
    torch = pytest.importorskip("torch")
    blocks = importlib.import_module("falak_ml.forecast._neural_blocks")
    recipe = forecast.neural("gru", num_layers=3, hidden_fc_sizes=[])
    network = blocks.Network(recipe, covariates=2)
    assert network.encoder.num_layers == 3
    assert len(network.head) == 1
    assert isinstance(network.head[0], torch.nn.Linear)
    assert network.head[0].in_features == recipe.hidden_size + 2


def _samples(model):
    return model.predict_samples(
        _series(),
        horizon=5,
        future=_series(51).tail(5).drop(columns="y"),
        num_samples=6,
        seed=44,
    )


@pytest.mark.parametrize("name", _MODELS)
def test_resume_sample_and_transfer(tmp_path, name):
    torch = pytest.importorskip("torch")
    recipe = _recipe(name)
    path = tmp_path / "model.npz"
    state = torch.random.get_rng_state().clone()
    recipe.fit(_series(), known=["event"], checkpoint=path)
    extended = dataclasses.replace(recipe, epochs=2)
    resumed = extended.fit(
        _series(), known=["event"], checkpoint=path, resume=True
    )
    resumed.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == extended
    expected = _samples(extended.fit(_series(), known=["event"]))
    pd.testing.assert_frame_equal(_samples(loaded), expected, check_exact=True)
    updated = loaded.fine_tune(_series(51), new_only=True)
    other = _series(56, "new")
    result = updated.fine_tune(other).predict(
        other, horizon=5, future=_series(61, "new").tail(5).drop(columns="y")
    )
    assert set(result.unique_id) == {"new"}
    assert np.isfinite(result.prediction).all()
    pd.testing.assert_frame_equal(_samples(loaded), expected, check_exact=True)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["gru", "deepar"])
def test_original_single_layer_archive(tmp_path, name):
    pytest.importorskip("torch")
    data = _series()[["unique_id", "ds", "y"]]
    original = forecast.neural(name, context=7, epochs=1).fit(data)
    path = tmp_path / "old.npz"
    original.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(arrays["metadata"].item())
    for field in ("activation", "hidden_fc_sizes", "recurrent_dropout"):
        del metadata["recipe"][field]
    arrays["metadata"] = json.dumps(metadata)
    np.savez(path, **arrays)
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=4),
        original.predict(data, horizon=4),
        check_exact=True,
    )


def test_stacked_direct_likelihood():
    pytest.importorskip("torch")
    recipe = forecast.neural(
        "lstm",
        context=7,
        block_size=3,
        num_layers=2,
        recurrent_dropout=0.3,
        hidden_fc_sizes=[6],
        activation="GELU",
        likelihood="gaussian",
        epochs=1,
    )
    model = recipe.fit(_series(), known=["event"])
    first = _samples(model)
    assert first.shape[0] == 30
    pd.testing.assert_frame_equal(first, _samples(model), check_exact=True)
