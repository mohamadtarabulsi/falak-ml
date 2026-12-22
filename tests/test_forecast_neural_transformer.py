# SPDX-License-Identifier: SUL-1.0
"""Trains stacked attention networks and checks causal and archive behavior."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(count=33):
    steps = np.arange(count)
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2026-01-01", periods=count),
            "event": (steps % 3 == 0).astype(float),
            "known_at": "2025-12-01",
            "y": steps % 7 + steps / 4,
        }
    )


def _recipe(name, **kwargs):
    pytest.importorskip("torch")
    settings = (
        {"num_decoder_layers": 3}
        if name == "transformer"
        else {"patch_length": 5, "patch_stride": 4}
    )
    return forecast.neural(
        name,
        context=11,
        block_size=3,
        hidden_size=8,
        epochs=1,
        calendar=False,
        num_attention_heads=2,
        dim_feedforward=13,
        num_encoder_layers=2,
        **settings,
        **kwargs,
    )


@pytest.mark.parametrize(
    "architecture, name, value",
    [
        ("transformer", "num_attention_heads", 3),
        ("transformer", "num_decoder_layers", False),
        ("transformer", "num_encoder_layers", 33),
        ("patchtst", "num_encoder_layers", 0),
        ("patchtst", "num_decoder_layers", 1),
        ("patchtst", "patch_length", 12),
        ("patchtst", "patch_stride", 4),
        ("patchtst", "dim_feedforward", 0),
        ("transformer", "patch_stride", 1),
        ("gru", "patch_length", 1),
        ("tft", "dim_feedforward", 4),
        ("tft", "num_encoder_layers", 1),
    ],
)
def test_unsupported_settings(architecture, name, value):
    with pytest.raises(ValueError, match=name):
        forecast.neural(architecture, context=11, **{name: value})


@pytest.mark.parametrize("name", ["transformer", "patchtst"])
def test_architecture_and_attention(name):
    data = _data()
    model = _recipe(name).fit(data, known=["event"])
    future = model.future_frame(data, horizon=3).assign(
        event=0.0, known_at="2026-01-01"
    )
    _, network = model.prepare_network(
        data.drop(columns="known_at"), future.drop(columns="known_at"), freq="D"
    )
    assert len(network.encode.extra) == 1
    for layer in [network.encode, *network.encode.extra]:
        assert layer.attend.num_heads == 2
        assert layer.feed[1].out_features == 13
    report = model.report(data, horizon=3, future=future).attention
    if name == "patchtst":
        assert (network.patch, network.stride, network.pad) == (5, 4, 2)
        tokens = data.ds.iloc[-11:].reset_index(drop=True)
        assert set(report.key_start) == set(tokens.iloc[[0, 4, 8]])
        assert set(report.key_ds) == set(tokens.iloc[[4, 8, 10]])
        assert set(report.channel) == {"y", "known:event"}
        groups = ["channel", "query_ds"]
    else:
        assert len(network.decode) == 2
        for layer in network.decode:
            assert layer.self_attn.num_heads == 2
            assert layer.linear1.out_features == 13
        assert network.cross_attention.num_heads == 2
        assert set(report.key_ds) == set(data.ds.iloc[-11:])
        groups = ["query_ds"]
    masses = report.groupby(groups).weight.sum()
    np.testing.assert_allclose(masses.to_numpy(), 1, atol=1e-6)
    baseline = model.predict(data, horizon=3, future=future)
    future.loc[2, "event"] = 1
    changed = model.predict(data, horizon=3, future=future)
    np.testing.assert_array_equal(
        baseline.prediction.iloc[:2], changed.prediction.iloc[:2]
    )
    assert baseline.prediction.iloc[-1] != changed.prediction.iloc[-1]


@pytest.mark.parametrize("name", ["transformer", "patchtst"])
def test_sampling_and_transfer(tmp_path, name):
    data = _data()
    trained = _recipe(name, dropout=0.15).fit(data, known=["event"])
    path = tmp_path / "network.npz"
    trained.save(path)
    loaded = forecast.load_neural(path)
    future = trained.future_frame(data, horizon=5).assign(
        event=0.0, known_at="2026-01-01"
    )

    def sample(model):
        return model.predict_samples(
            data, horizon=5, future=future, num_samples=6, seed=44
        )

    expected = sample(trained)
    assert loaded.recipe == trained.recipe
    pd.testing.assert_frame_equal(sample(loaded), expected, check_exact=True)
    updated = loaded.fine_tune(_data(38), new_only=True)
    transfer_data = _data(42).assign(unique_id="other")
    transferred = updated.fine_tune(transfer_data)
    leads = transferred.future_frame(transfer_data, horizon=3).assign(
        event=0.0, known_at="2026-01-01"
    )
    result = transferred.predict(transfer_data, horizon=3, future=leads)
    assert set(result.unique_id) == {"other"}
    assert np.isfinite(result.prediction).all()
    pd.testing.assert_frame_equal(sample(loaded), expected, check_exact=True)


@pytest.mark.parametrize("name", ["transformer", "patchtst"])
def test_resume_and_compatibility(tmp_path, name):
    data = _data()
    path = tmp_path / "network.npz"
    recipe = _recipe(name)
    recipe.fit(data, checkpoint=path)
    extended = dataclasses.replace(recipe, epochs=2)
    with pytest.raises(ValueError):
        dataclasses.replace(extended, num_attention_heads=1).fit(
            data, checkpoint=path, resume=True
        )
    resumed = extended.fit(data, checkpoint=path, resume=True)
    pd.testing.assert_frame_equal(
        resumed.predict(data, horizon=5),
        extended.fit(data).predict(data, horizon=5),
        check_exact=True,
    )
    old = forecast.neural(name, context=7, epochs=1).fit(data)
    old.save(path)
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    metadata = json.loads(weights["metadata"].item())
    for field in (
        "num_encoder_layers",
        "num_decoder_layers",
        "dim_feedforward",
        "patch_length",
        "patch_stride",
    ):
        del metadata["recipe"][field]
    np.savez(path, **{**weights, "metadata": json.dumps(metadata)})
    reader = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        reader.predict(data, horizon=2),
        old.predict(data, horizon=2),
        check_exact=True,
    )
