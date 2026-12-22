# SPDX-License-Identifier: SUL-1.0
"""Checks dense block shape, residual sequencing and fitted persistence."""

import dataclasses
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(n=46):
    steps = np.arange(n)
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2025-01-01", periods=n),
            "y": np.sin(steps) + steps / 5,
            "event": steps % 3,
            "known_at": "2024-12-01",
        }
    )


def _recipe(name):
    options = (
        dict(
            num_encoder_layers=1,
            num_decoder_layers=3,
            decoder_output_dim=5,
            temporal_decoder_hidden=7,
        )
        if name == "tide"
        else dict(num_blocks=3, ff_size=13, normalize_before=False)
    )
    return forecast.neural(
        name,
        context=7,
        block_size=3,
        hidden_size=8,
        calendar=False,
        epochs=1,
        likelihood="gaussian",
        **options,
    )


@pytest.mark.parametrize(
    "name, option, value",
    [
        ("tide", "num_encoder_layers", 0),
        ("tide", "num_decoder_layers", 33),
        ("tide", "decoder_output_dim", False),
        ("tide", "temporal_decoder_hidden", -1),
        ("tide", "dim_feedforward", 4),
        ("tide", "ff_size", 4),
        ("tsmixer", "num_blocks", 33),
        ("tsmixer", "num_blocks", True),
        ("tsmixer", "ff_size", 1.5),
        ("tsmixer", "normalize_before", 0),
        ("tsmixer", "decoder_output_dim", 1),
        ("tsmixer", "temporal_decoder_hidden", 2),
        ("transformer", "normalize_before", False),
    ],
)
def test_invalid_controls(name, option, value):
    with pytest.raises(ValueError, match=option):
        forecast.neural(name, **{option: value})


def test_tide_depth_and_dimensions():
    torch = pytest.importorskip("torch")
    blocks = importlib.import_module("falak_ml.forecast._neural_blocks")
    model = blocks.DenseEncoder(_recipe("tide"), covariates=1)
    assert len(model.encoder) == 1 and len(model.decoder) == 3
    assert model.decoder[-1].skip.out_features == 15
    assert model.temporal.skip.in_features == 6
    assert model.temporal.project[0].out_features == 7
    assert model(torch.ones(4, 7, 2), torch.ones(4, 2, 1)).shape == (4, 2)


@pytest.mark.parametrize("before", [False, True, None])
def test_mixer_normalization_order(before):
    torch = pytest.importorskip("torch")
    blocks = importlib.import_module("falak_ml.forecast._neural_blocks")
    recipe = dataclasses.replace(_recipe("tsmixer"), normalize_before=before)
    model = blocks.Mixer(recipe, covariates=1)
    assert len(model.layers) == 3
    layer = model.layers[0]
    assert layer.time[0].out_features == 8
    assert layer.channel[0].out_features == 13

    def mix(values):
        return layer.time(values.transpose(1, 2)).transpose(1, 2)

    inputs = torch.arange(28, dtype=torch.float32).reshape(2, 7, 2)
    if before is False:
        state = layer.time_norm(inputs + mix(inputs))
        expected = layer.feature_norm(state + layer.channel(state))
    else:
        state = inputs + mix(layer.time_norm(inputs))
        expected = state + layer.channel(layer.feature_norm(state))
    torch.testing.assert_close(layer(inputs), expected)


@pytest.mark.parametrize("name", ["tide", "tsmixer"])
def test_fit_and_update_with_known_inputs(tmp_path, name):
    pytest.importorskip("torch")
    data = _data()
    recipe = _recipe(name)
    path = tmp_path / "resume.npz"
    recipe.fit(data, known=["event"], checkpoint=path)
    extended = dataclasses.replace(recipe, epochs=2)
    change = (
        {"temporal_decoder_hidden": 6}
        if name == "tide"
        else {"normalize_before": True}
    )
    with pytest.raises(ValueError):
        dataclasses.replace(extended, **change).fit(
            data, known=["event"], checkpoint=path, resume=True
        )
    model = extended.fit(data, known=["event"], checkpoint=path, resume=True)
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == extended
    future = _data(51).drop(columns="y").tail(5)

    def sample(trained):
        return trained.predict_samples(
            data, horizon=5, future=future, num_samples=6, seed=44
        )

    expected = sample(extended.fit(data, known=["event"]))
    pd.testing.assert_frame_equal(sample(loaded), expected, check_exact=True)
    updated = loaded.fine_tune(_data(51), new_only=True)
    other = _data(56).assign(unique_id="other")
    transferred = updated.fine_tune(other)
    result = transferred.predict(
        other,
        horizon=5,
        future=_data(61).drop(columns="y").tail(5).assign(unique_id="other"),
    )
    assert set(result.unique_id) == {"other"}
    assert np.isfinite(result.prediction).all()
    pd.testing.assert_frame_equal(sample(loaded), expected, check_exact=True)


@pytest.mark.parametrize("name", ["tide", "tsmixer"])
def test_old_defaults(tmp_path, name):
    pytest.importorskip("torch")
    data = _data().drop(columns=["event", "known_at"])
    model = forecast.neural(name, context=7, epochs=1).fit(data)
    path = tmp_path / "legacy.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    metadata = json.loads(weights["metadata"].item())
    for key in (
        "temporal_decoder_hidden",
        "decoder_output_dim",
        "ff_size",
        "normalize_before",
    ):
        del metadata["recipe"][key]
    np.savez(path, **{**weights, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=3),
        loaded.predict(data, horizon=3),
        check_exact=True,
    )
