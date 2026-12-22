# SPDX-License-Identifier: SUL-1.0
"""Checks learned feedforward gates, normalizers and attention masking."""

import copy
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


@pytest.mark.parametrize(
    "model, option, value",
    [
        ("gru", "norm_type", "RMSNorm"),
        ("tft", "norm_type", "unknown"),
        ("transformer", "norm_type", True),
        ("transformer", "feed_forward", "GEGLU"),
        ("tft", "activation", "ReLU"),
        ("tft", "feed_forward", "invalid"),
        ("patchtst", "activation", "tanh"),
        ("transformer", "activation", "GatedResidualNetwork"),
        ("transformer", "hidden_fc_sizes", (12,)),
    ],
)
def test_rejects_unavailable_settings(model, option, value):
    with pytest.raises(ValueError, match=option):
        forecast.neural(model, **{option: value})


@pytest.mark.parametrize(
    "gate", ["glu", "bilinear", "reglu", "geglu", "swiglu"]
)
def test_gate_gradients(gate):
    torch = pytest.importorskip("torch")
    feed = pytest.importorskip("falak_ml.forecast._neural_feedforward")
    state = torch.tensor([[2.0, -3.0, -0.25, 0.75]], requires_grad=True)
    value, signal = state.detach().chunk(2, dim=-1)
    expected = {
        "glu": torch.sigmoid(signal),
        "bilinear": signal,
        "reglu": signal.relu(),
        "geglu": torch.nn.functional.gelu(signal),
        "swiglu": signal * torch.sigmoid(signal),
    }
    result = feed.Gate(gate)(state)
    torch.testing.assert_close(result, value * expected[gate])
    result.sum().backward()
    for branch in state.grad.chunk(2, dim=-1):
        assert torch.isfinite(branch).all()
        assert branch.abs().sum() > 0


@pytest.mark.parametrize("activation", [None, "relu", "gelu", "reglu", "geglu"])
def test_decoder_keeps_activation_after_copy(activation):
    torch = pytest.importorskip("torch")
    feed = pytest.importorskip("falak_ml.forecast._neural_feedforward")
    layer = feed.decoder(4, 2, 8, activation, None)
    state = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    expected = layer(state, state)
    torch.testing.assert_close(copy.deepcopy(layer)(state, state), expected)


def test_normalization_is_per_token():
    torch = pytest.importorskip("torch")
    feed = pytest.importorskip("falak_ml.forecast._neural_feedforward")
    state = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])
    norm = feed.normalization(2, "rmsnorm")
    result = norm(state)
    expected = state / torch.sqrt(
        state.square().mean(dim=-1, keepdim=True) + 1e-5
    )
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    torch.testing.assert_close(norm.weight.grad, expected[0, 0])
    free = feed.normalization(2, "layernormnobias")
    assert not list(free.parameters())
    torch.testing.assert_close(free(state), torch.nn.LayerNorm(2)(state))


@pytest.mark.parametrize(
    "name, settings",
    [
        ("tft", dict(feed_forward="GEGLU", norm_type="LayerNormNoBias")),
        (
            "transformer",
            dict(
                activation="SwiGLU", norm_type="RMSNorm", num_decoder_layers=2
            ),
        ),
        ("patchtst", dict(activation="Bilinear", norm_type="RMSNorm")),
    ],
)
def test_training_causality_and_sampling(tmp_path, name, settings):
    pytest.importorskip("torch")
    data = _data()
    fitted = forecast.neural(
        name,
        context=11,
        block_size=3,
        hidden_size=8,
        epochs=2,
        calendar=False,
        dropout=0.1,
        **settings,
    ).fit(data, known=["event"])
    future = fitted.future_frame(data, horizon=3).assign(
        event=0.0, known_at="2026-01-01"
    )
    baseline = fitted.predict(data, horizon=3, future=future)
    future.loc[2, "event"] = 1
    changed = fitted.predict(data, horizon=3, future=future)
    np.testing.assert_array_equal(
        baseline.prediction.iloc[:2], changed.prediction.iloc[:2]
    )
    assert baseline.prediction.iloc[-1] != changed.prediction.iloc[-1]
    attention = fitted.report(data, horizon=3, future=future).attention
    assert np.isfinite(attention.weight).all()
    path = tmp_path / "network.npz"
    fitted.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == fitted.recipe

    def draws(model):
        return model.predict_samples(
            data, horizon=3, future=future, num_samples=6, seed=42
        )

    sample = draws(fitted)
    pd.testing.assert_frame_equal(draws(loaded), sample, check_exact=True)
    assert sample.groupby("ds").prediction.nunique().max() > 1
    extended = _data(39)
    updated = loaded.fine_tune(extended, new_only=True)
    future = updated.future_frame(extended, horizon=3).assign(
        event=0.0, known_at="2026-01-01"
    )
    assert np.isfinite(
        updated.predict(extended, horizon=3, future=future).prediction
    ).all()


@pytest.mark.parametrize("name", ["transformer", "patchtst", "tft"])
def test_preexisting_archives_keep_the_same_forecasts(tmp_path, name):
    pytest.importorskip("torch")
    data = _data()
    recipe = forecast.neural(name, context=7, hidden_size=8, epochs=1)
    old = recipe.fit(data)
    expected = old.predict(data, horizon=2)
    path = tmp_path / "network.npz"
    old.save(path)
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    metadata = json.loads(weights["metadata"].item())
    for field in ("norm_type", "feed_forward"):
        del metadata["recipe"][field]
    np.savez(path, **{**weights, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=2), expected, check_exact=True
    )
